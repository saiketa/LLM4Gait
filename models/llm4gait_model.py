"""
LLM4Gait Multimodal Foundation Model for Stage 2 (Causal Pretraining) and Stage 3 (Multi-Task Instruction Tuning).

Architecture:
  - Pretrained Stage-1 `SensorTransformer` encoder + semantic projection layer.
  - Continuous physical scale side-channel injecting per-patch `log1p(RMS)` and `log1p(peak)`
    via gated linear projections into the language backbone input space.
  - `MultimodalDecoderLM` for unified `[Sensor | Text]` block-causal autoregressive modeling
    and greedy/top-k decoding across all 8 downstream gait tasks.
"""

from __future__ import annotations

from collections import OrderedDict
import inspect
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.tasks import BASE_TEXT_VOCAB, DEFAULT_CODEBOOK_SIZE, EOS_TOKEN_ID, PATCH_SAMPLES, STEM_STRIDE
from models.language_backbone import BackboneConfig, MultimodalDecoderLM
from models.sensor_backbone import SensorTransformer, SensorTransformerConfig
from utils.runtime import load_weights_payload


class LLM4GaitModel(nn.Module):
    def __init__(
        self,
        lm_cfg: BackboneConfig,
        tokenizer_ckpt: Optional[str] = None,
        init_mode: str = "gpt2",
        sensor_hidden_dim: int = 768,
        sensor_codebook_size: int = DEFAULT_CODEBOOK_SIZE,
        patch_samples: int = PATCH_SAMPLES,
        stem_stride: int = STEM_STRIDE,
        local_gpt2_root: Optional[str] = None,
        unfreeze_top_blocks: int = 0,
    ):
        super().__init__()
        self.sensor_codebook_size = sensor_codebook_size

        if init_mode == "scratch":
            self.lm_backbone = MultimodalDecoderLM(lm_cfg)
        elif init_mode.startswith("gpt2"):
            local_dir = None
            if local_gpt2_root:
                cand = os.path.join(local_gpt2_root, init_mode)
                if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "config.json")):
                    local_dir = cand
            self.lm_backbone = MultimodalDecoderLM.from_hf_gpt2(
                arch_name=init_mode, dropout_rate=lm_cfg.dropout_rate, local_weights_dir=local_dir
            )
        else:
            raise ValueError(f"Unsupported init_mode='{init_mode}'")

        if self.lm_backbone.cfg.text_vocab_size < BASE_TEXT_VOCAB:
            self.lm_backbone.resize_token_embeddings(BASE_TEXT_VOCAB)
        self.lm_backbone.expand_output_head(self.lm_backbone.cfg.text_vocab_size + sensor_codebook_size)

        default_heads = 12 if sensor_hidden_dim % 12 == 0 else (8 if sensor_hidden_dim % 8 == 0 else max(1, sensor_hidden_dim // 32))
        enc_cfg_dict: Dict = dict(
            num_layers=12,
            num_heads=default_heads,
            hidden_dim=sensor_hidden_dim,
            max_seq_len=1024,
            patch_samples=patch_samples,
            stem_stride=stem_stride,
            use_bias=False,
            dropout_rate=0.0,
            in_channels=1,
            conv_channels=16,
        )

        self.semantic_proj: nn.Module = nn.Identity()
        bridge_in_dim = sensor_hidden_dim

        if tokenizer_ckpt is not None:
            tok_payload = load_weights_payload(tokenizer_ckpt)
            saved_enc_cfg = tok_payload.get("enc_cfg_dict", {})
            for key in enc_cfg_dict:
                if key in saved_enc_cfg:
                    enc_cfg_dict[key] = saved_enc_cfg[key]
            bridge_in_dim = enc_cfg_dict["hidden_dim"]
            self.sensor_encoder = SensorTransformer(SensorTransformerConfig(**enc_cfg_dict))

            tok_weights = {k.removeprefix("_orig_mod."): v for k, v in tok_payload["model"].items()}
            enc_weights = OrderedDict()
            for k, v in tok_weights.items():
                if k.startswith("autoencoder.encoder."):
                    enc_weights[k[len("autoencoder.encoder."):]] = v
                elif k.startswith("encoder."):
                    enc_weights[k[len("encoder."):]] = v
            self.sensor_encoder.load_state_dict(enc_weights)

            if "semantic_proj.weight" in tok_weights:
                out_d, in_d = tok_weights["semantic_proj.weight"].shape
                self.semantic_proj = nn.Linear(in_d, out_d)
                self.semantic_proj.load_state_dict(
                    {"weight": tok_weights["semantic_proj.weight"], "bias": tok_weights["semantic_proj.bias"]}
                )
                bridge_in_dim = out_d
        else:
            self.sensor_encoder = SensorTransformer(SensorTransformerConfig(**enc_cfg_dict))

        self.enc_cfg_dict = enc_cfg_dict
        self.configure_encoder_unfreezing(unfreeze_top_blocks)

        lm_dim = self.lm_backbone.cfg.hidden_dim
        self.channel_embed = nn.Embedding(enc_cfg_dict.get("max_channel_vocab", 256), lm_dim)
        self.modality_bridge: nn.Module = (
            nn.Sequential(nn.Linear(bridge_in_dim, lm_dim), nn.GELU()) if bridge_in_dim != lm_dim else nn.Identity()
        )
        self.modality_bridge.apply(self._init_linear)

        # Continuous physical amplitude side-channel (per-patch log1p RMS & peak)
        self.rms_scale_proj = nn.Linear(1, lm_dim, bias=False)
        self.peak_scale_proj = nn.Linear(1, lm_dim, bias=False)
        self.scale_gate = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        nn.init.normal_(self.rms_scale_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.peak_scale_proj.weight, mean=0.0, std=0.02)

    @staticmethod
    def _init_linear(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def configure_encoder_unfreezing(self, num_top_layers: int = 0) -> None:
        """Freeze sensor encoder by default; optionally unfreeze top-K blocks + final norm + semantic_proj."""
        for p in self.sensor_encoder.parameters():
            p.requires_grad = False
        if isinstance(self.semantic_proj, nn.Linear):
            for p in self.semantic_proj.parameters():
                p.requires_grad = False
        if num_top_layers > 0:
            depth = len(self.sensor_encoder.layers)
            for layer in self.sensor_encoder.layers[max(0, depth - num_top_layers):]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.sensor_encoder.final_norm.parameters():
                p.requires_grad = True
            if isinstance(self.semantic_proj, nn.Linear):
                for p in self.semantic_proj.parameters():
                    p.requires_grad = True

    def load_checkpoint_weights(self, state_dict: dict) -> None:
        cleaned = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
        if "semantic_proj.weight" in cleaned and not isinstance(self.semantic_proj, nn.Linear):
            out_d, in_d = cleaned["semantic_proj.weight"].shape
            self.semantic_proj = nn.Linear(in_d, out_d)
            if out_d == self.lm_backbone.cfg.hidden_dim:
                self.modality_bridge = nn.Identity()
        self.load_state_dict(cleaned, strict=True)

    def encode_sensor_patches(
        self,
        patches: torch.Tensor,
        channel_ids: torch.Tensor,
        patch_indices: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        enc_mask = valid_mask.unsqueeze(1).repeat(1, patches.size(1), 1).unsqueeze(1)
        hidden = self.sensor_encoder(patches, channel_ids=channel_ids, patch_indices=patch_indices, attn_mask=enc_mask)
        hidden = self.semantic_proj(hidden)
        hidden = self.modality_bridge(hidden)

        dev_kind = patches.device.type if patches.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_kind, enabled=False):
            p_fp32 = patches.float()
            mask_f = valid_mask.unsqueeze(-1).float()
            log_rms = torch.log1p(torch.sqrt((p_fp32 ** 2).mean(dim=-1, keepdim=True) + 1e-6)) * mask_f
            log_peak = torch.log1p(p_fp32.abs().amax(dim=-1, keepdim=True)) * mask_f
        scale_feat = self.rms_scale_proj(log_rms.to(hidden.dtype)) + self.peak_scale_proj(log_peak.to(hidden.dtype))

        return hidden + self.channel_embed(channel_ids) + self.scale_gate.to(hidden.dtype) * scale_feat

    def forward(
        self,
        patches: Optional[torch.Tensor] = None,
        sensor_targets: Optional[torch.Tensor] = None,
        text_ids: Optional[torch.Tensor] = None,
        text_targets: Optional[torch.Tensor] = None,
        channel_ids: Optional[torch.Tensor] = None,
        patch_indices: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        sensor_attn_mask=None,
        joint_attn_mask=None,
    ):
        sensor_embeds = (
            self.encode_sensor_patches(patches, channel_ids, patch_indices, valid_mask)
            if patches is not None
            else None
        )
        logits, loss, acc = self.lm_backbone(
            sensor_embeds=sensor_embeds,
            sensor_targets=sensor_targets,
            text_ids=text_ids,
            text_targets=text_targets,
            sensor_step_ids=patch_indices,
            sensor_attn_mask=sensor_attn_mask,
            joint_attn_mask=joint_attn_mask,
        )
        phase = "train" if self.training else "val"
        stats = {}
        if loss is not None:
            stats[f"{phase}/loss"] = float(loss.item())
        if acc is not None:
            stats[f"{phase}/accuracy"] = float(acc.item())
        return loss, stats, logits

    @torch.no_grad()
    def decode_autoregressive(
        self,
        patches: torch.Tensor,
        prompt_ids: torch.Tensor,
        channel_ids: torch.Tensor,
        patch_indices: torch.Tensor,
        valid_mask: torch.Tensor,
        joint_attn_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 5,
        temperature: float = 1.0,
        top_k: Optional[int] = 1,
        eos_id: int = EOS_TOKEN_ID,
    ) -> torch.Tensor:
        """Greedy or top-k plain-text generation conditioned on inertial sensor tokens."""
        sensor_embeds = (
            self.encode_sensor_patches(patches, channel_ids, patch_indices, valid_mask)
            if patches is not None
            else None
        )
        seq = prompt_ids
        mask = joint_attn_mask
        done = torch.zeros(seq.size(0), dtype=torch.bool, device=seq.device)

        for _ in range(max_new_tokens):
            logits, _, _ = self.lm_backbone(
                sensor_embeds=sensor_embeds,
                text_ids=seq,
                sensor_step_ids=patch_indices,
                joint_attn_mask=mask,
            )
            step_logits = logits[:, -1, :50257] / max(temperature, 1e-5)
            if top_k == 1:
                next_tok = step_logits.argmax(dim=-1, keepdim=True)
            else:
                if top_k is not None:
                    thresh, _ = torch.topk(step_logits, min(top_k, step_logits.size(-1)))
                    step_logits[step_logits < thresh[:, [-1]]] = -float("inf")
                next_tok = torch.multinomial(F.softmax(step_logits, dim=-1), num_samples=1)

            seq = torch.cat((seq, next_tok), dim=1)
            if mask is not None:
                bsz, _, cur_len, _ = mask.shape
                ext = torch.zeros((bsz, 1, cur_len + 1, cur_len + 1), dtype=mask.dtype, device=mask.device)
                ext[:, :, :cur_len, :cur_len] = mask
                ext[:, :, cur_len, :cur_len] = mask[:, :, cur_len - 1, :cur_len]
                ext[:, :, cur_len, cur_len] = 1
                mask = ext

            done = done | (next_tok.squeeze(-1) == eos_id)
            if bool(done.all().item()):
                break

        return seq

    def count_parameters(self, exclude_pos_embed: bool = True) -> int:
        total = sum(p.numel() for p in self.parameters())
        if exclude_pos_embed:
            total -= self.lm_backbone.pos_embed.weight.numel()
        return total

    def build_adamw_optimizer(self, weight_decay: float, lr: float, betas, device_kind: str) -> torch.optim.AdamW:
        trainable = [p for p in self.parameters() if p.requires_grad]
        decay_group = [p for p in trainable if p.dim() >= 2]
        no_decay_group = [p for p in trainable if p.dim() < 2]
        groups = [
            {"params": decay_group, "weight_decay": weight_decay},
            {"params": no_decay_group, "weight_decay": 0.0},
        ]
        use_fused = ("fused" in inspect.signature(torch.optim.AdamW).parameters) and (device_kind == "cuda")
        return torch.optim.AdamW(groups, lr=lr, betas=betas, **({"fused": True} if use_fused else {}))
