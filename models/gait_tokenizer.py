"""
Stage 1 Text-Aligned Amplitude-Shape Disentangled RVQ Tokenizer for LLM4Gait.

Components:
  1. DisentangledRVQAutoencoder: separates latent vectors into physical amplitude and
     unit-norm waveform shape, quantizes shape via K-level RVQ, recombines quantized shape
     with amplitude + calibrated scale embedding, and optimizes raw waveform,
     temporal derivative (jerk), cross-axis resultant magnitude, and scale losses.
  2. TextAlignedGaitTokenizer: aligns encoder token representations with frozen pretrained
     GPT-2 word embeddings via gradient-reversal adversarial alignment + 1st/2nd moment
     matching + multi-bandwidth RBF MMD^2.
"""

from __future__ import annotations

import inspect
from typing import Optional

import torch
from torch import nn
from torch.autograd import Function
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from models.residual_quantizer import ResidualVectorQuantizer
from models.sensor_backbone import SensorTransformer, SensorTransformerConfig


class GradientReversal(Function):
    """Identity forward pass with scaled negative gradients on backward pass."""

    @staticmethod
    def forward(ctx, features: torch.Tensor, grl_weight: float):
        ctx.grl_weight = grl_weight
        return features.view_as(features)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out.neg() * ctx.grl_weight, None


class DisentangledRVQAutoencoder(nn.Module):
    """Amplitude-shape disentangled RVQ autoencoder with physics-inspired reconstruction."""

    def __init__(
        self,
        enc_cfg: SensorTransformerConfig,
        dec_cfg: SensorTransformerConfig,
        codebook_size: int = 1024,
        code_dim: int = 128,
        num_stages: int = 4,
        commit_weight: float = 0.25,
        rotation_trick: bool = True,
        stage_dropout_prob: float = 0.1,
        smooth_l1: bool = True,
        jerk_weight: float = 0.5,
        mag_weight: float = 0.5,
        scale_weight: float = 0.2,
    ):
        super().__init__()
        if dec_cfg.in_channels != code_dim:
            dec_cfg.in_channels = code_dim

        self.patch_samples = enc_cfg.patch_samples
        self.num_stages = num_stages
        self.jerk_weight = jerk_weight
        self.mag_weight = mag_weight
        self.scale_weight = scale_weight

        self.encoder = SensorTransformer(enc_cfg)
        self.waveform_decoder = SensorTransformer(dec_cfg)
        self.rvq = ResidualVectorQuantizer(
            vocab_size=codebook_size,
            dim=code_dim,
            num_stages=num_stages,
            commit_weight=commit_weight,
            rotation_trick=rotation_trick,
            stage_dropout_prob=stage_dropout_prob,
        )

        self.latent_proj = nn.Sequential(
            nn.Linear(enc_cfg.hidden_dim, enc_cfg.hidden_dim),
            nn.Tanh(),
            nn.Linear(enc_cfg.hidden_dim, code_dim),
        )
        self.scale_predictor = nn.Sequential(
            nn.Linear(code_dim, code_dim // 2),
            nn.GELU(),
            nn.Linear(code_dim // 2, 1),
        )
        self.scale_injection = nn.Linear(1, code_dim, bias=False)

        self.waveform_head = nn.Sequential(
            nn.Linear(dec_cfg.hidden_dim, dec_cfg.hidden_dim),
            nn.Tanh(),
            nn.Linear(dec_cfg.hidden_dim, self.patch_samples),
        )

        for head in (
            self.latent_proj,
            self.scale_predictor,
            self.scale_injection,
            self.waveform_head,
        ):
            head.apply(self._init_linear)

        self.recon_criterion = F.smooth_l1_loss if smooth_l1 else F.mse_loss

    @staticmethod
    def _init_linear(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def encode_and_quantize(
        self,
        patches: torch.Tensor,
        channel_ids: Optional[torch.Tensor] = None,
        patch_indices: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ):
        enc_hidden = self.encoder(patches, channel_ids=channel_ids, patch_indices=patch_indices, attn_mask=attn_mask)
        dev_kind = patches.device.type if patches.device.type in ("cuda", "cpu", "mps") else "cpu"

        with torch.amp.autocast(device_type=dev_kind, enabled=False):
            latent = self.latent_proj(enc_hidden.type_as(self.latent_proj[-1].weight)).float()
            amplitude = latent.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            unit_shape = latent / amplitude
            pred_log_rms = F.softplus(self.scale_predictor(latent))

            if valid_mask is not None and not bool(valid_mask.all()):
                q_active, commit_loss, active_codes = self.rvq(unit_shape[valid_mask])
                q_shape = torch.zeros_like(unit_shape)
                q_shape[valid_mask] = q_active
                code_indices = torch.zeros(
                    (patches.size(0), patches.size(1), self.num_stages),
                    dtype=active_codes.dtype,
                    device=active_codes.device,
                )
                code_indices[valid_mask] = active_codes
                code_indices = code_indices.view(-1, self.num_stages)
            else:
                q_shape, commit_loss, code_indices = self.rvq(unit_shape)

            recombined = amplitude * q_shape + self.scale_injection(pred_log_rms)
            if valid_mask is not None:
                recombined = recombined * valid_mask.unsqueeze(-1).float()

        return recombined, code_indices, commit_loss, enc_hidden, pred_log_rms

    def extract_code_ids(
        self,
        patches: torch.Tensor,
        channel_ids: Optional[torch.Tensor] = None,
        patch_indices: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        stage_index: Optional[int] = 0,
    ) -> torch.Tensor:
        attn_mask = None if valid_mask is None else valid_mask.unsqueeze(1).repeat(1, patches.size(1), 1).unsqueeze(1)
        _, code_indices, _, _, _ = self.encode_and_quantize(
            patches, channel_ids=channel_ids, patch_indices=patch_indices, attn_mask=attn_mask, valid_mask=valid_mask
        )
        if stage_index is None:
            return code_indices.view(patches.size(0), patches.size(1), self.num_stages)
        return code_indices[:, stage_index].view(patches.size(0), patches.size(1))

    def decode_waveform(
        self,
        recombined: torch.Tensor,
        channel_ids: Optional[torch.Tensor] = None,
        patch_indices: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        wave_h = self.waveform_decoder(recombined, channel_ids=channel_ids, patch_indices=patch_indices, attn_mask=attn_mask)
        return self.waveform_head(wave_h)

    def masked_recon_loss(self, pred: torch.Tensor, target: torch.Tensor, weight_mask: torch.Tensor) -> torch.Tensor:
        denom = weight_mask.sum().clamp_min(1.0)
        return (self.recon_criterion(pred, target, reduction="none") * weight_mask).sum() / denom

    def _resultant_magnitude_loss(
        self,
        pred_wave: torch.Tensor,
        target_wave: torch.Tensor,
        patch_indices: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_tok, patch_len = pred_wave.shape
        step_ids = patch_indices.clamp(min=0)
        num_steps = int(step_ids.max().item()) + 1
        mask_f = valid_mask.unsqueeze(-1).float()

        pred_sq = (pred_wave.float() ** 2) * mask_f
        tgt_sq = (target_wave.float() ** 2) * mask_f
        idx_exp = step_ids.unsqueeze(-1).expand(bsz, n_tok, patch_len)

        pred_sum_sq = torch.zeros((bsz, num_steps, patch_len), dtype=torch.float32, device=pred_wave.device)
        tgt_sum_sq = torch.zeros((bsz, num_steps, patch_len), dtype=torch.float32, device=pred_wave.device)
        pred_sum_sq.scatter_add_(1, idx_exp, pred_sq)
        tgt_sum_sq.scatter_add_(1, idx_exp, tgt_sq)

        step_counts = torch.zeros((bsz, num_steps, 1), dtype=torch.float32, device=pred_wave.device)
        step_counts.scatter_add_(1, step_ids.unsqueeze(-1), mask_f)
        valid_steps = (step_counts > 0).float().expand(bsz, num_steps, patch_len)

        return self.masked_recon_loss(torch.sqrt(pred_sum_sq + 1e-6), torch.sqrt(tgt_sum_sq + 1e-6), valid_steps)

    def forward(
        self,
        patches: torch.Tensor,
        target_wave: torch.Tensor,
        channel_ids: Optional[torch.Tensor] = None,
        patch_indices: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ):
        attn_mask = valid_mask.unsqueeze(1).repeat(1, patches.size(1), 1).unsqueeze(1)
        recombined, code_indices, commit_loss, enc_hidden, pred_log_rms = self.encode_and_quantize(
            patches, channel_ids=channel_ids, patch_indices=patch_indices, attn_mask=attn_mask, valid_mask=valid_mask
        )
        pred_wave = self.decode_waveform(
            recombined, channel_ids=channel_ids, patch_indices=patch_indices, attn_mask=attn_mask
        )

        wave_loss = self.masked_recon_loss(pred_wave, target_wave, valid_mask.unsqueeze(-1).expand_as(pred_wave).float())

        pred_jerk = pred_wave[:, :, 1:] - pred_wave[:, :, :-1]
        tgt_jerk = target_wave[:, :, 1:] - target_wave[:, :, :-1]
        jerk_loss = self.masked_recon_loss(pred_jerk, tgt_jerk, valid_mask.unsqueeze(-1).expand_as(pred_jerk).float())

        mag_loss = (
            self._resultant_magnitude_loss(pred_wave, target_wave, patch_indices, valid_mask)
            if patch_indices is not None
            else patches.new_tensor(0.0)
        )

        tgt_log_rms = torch.log1p(torch.sqrt((target_wave.float() ** 2).mean(dim=-1, keepdim=True) + 1e-6))
        scale_loss = self.masked_recon_loss(pred_log_rms, tgt_log_rms, valid_mask.unsqueeze(-1).float())

        total_loss = (
            commit_loss
            + wave_loss
            + self.jerk_weight * jerk_loss
            + self.mag_weight * mag_loss
            + self.scale_weight * scale_loss
        )

        phase = "train" if self.training else "val"
        stats = {
            f"{phase}/commit_loss": float(commit_loss.detach().mean().item()),
            f"{phase}/wave_loss": float(wave_loss.detach().mean().item()),
            f"{phase}/jerk_loss": float(jerk_loss.detach().mean().item()),
            f"{phase}/mag_loss": float(mag_loss.detach().mean().item()),
            f"{phase}/scale_loss": float(scale_loss.detach().mean().item()),
            f"{phase}/total_loss": float(total_loss.detach().mean().item()),
        }
        with torch.no_grad():
            flat_valid = valid_mask.reshape(-1) if valid_mask is not None else None
            for k in range(self.num_stages):
                codes_k = code_indices[:, k]
                if flat_valid is not None:
                    codes_k = codes_k[flat_valid]
                hist = torch.bincount(codes_k, minlength=self.rvq.vocab_size).float()
                probs = hist / hist.sum().clamp_min(1.0)
                nz = probs[probs > 0]
                ppl = torch.exp(-(nz * torch.log(nz)).sum()) if nz.numel() > 0 else torch.tensor(0.0, device=patches.device)
                stats[f"{phase}/ppl_s{k}"] = float(ppl.item())
                stats[f"{phase}/active_s{k}"] = float((hist > 0).float().mean().item())

        return total_loss, enc_hidden, stats


class TextAlignedGaitTokenizer(nn.Module):
    """Stage-1 Tokenizer combining `DisentangledRVQAutoencoder` with language-space alignment."""

    def __init__(
        self,
        enc_cfg: SensorTransformerConfig,
        dec_cfg: SensorTransformerConfig,
        codebook_size: int = 1024,
        code_dim: int = 128,
        num_stages: int = 4,
        commit_weight: float = 0.25,
        rotation_trick: bool = True,
        stage_dropout_prob: float = 0.1,
        jerk_weight: float = 0.5,
        mag_weight: float = 0.5,
        scale_weight: float = 0.2,
        text_backbone_source: str = "gpt2",
        init_text_embeddings: bool = True,
    ):
        super().__init__()
        self.autoencoder = DisentangledRVQAutoencoder(
            enc_cfg=enc_cfg,
            dec_cfg=dec_cfg,
            codebook_size=codebook_size,
            code_dim=code_dim,
            num_stages=num_stages,
            commit_weight=commit_weight,
            rotation_trick=rotation_trick,
            stage_dropout_prob=stage_dropout_prob,
            jerk_weight=jerk_weight,
            mag_weight=mag_weight,
            scale_weight=scale_weight,
        )
        self.semantic_proj = nn.Linear(enc_cfg.hidden_dim, 768)
        nn.init.normal_(self.semantic_proj.weight, mean=0.0, std=0.005)
        nn.init.zeros_(self.semantic_proj.bias)

        self.modality_discriminator = nn.Sequential(
            nn.Linear(768, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 2),
        )
        for module in self.modality_discriminator:
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        self.frozen_text_embed = nn.Embedding(50257, 768, _freeze=True)
        if init_text_embeddings:
            hf_model = GPT2LMHeadModel.from_pretrained(text_backbone_source)
            self.frozen_text_embed.weight.data.copy_(hf_model.state_dict()["transformer.wte.weight"])

    @staticmethod
    def _moment_and_mmd_loss(sensor_vecs: torch.Tensor, text_vecs: torch.Tensor, max_mmd_points: int = 256):
        s_fp32, t_fp32 = sensor_vecs.float(), text_vecs.float()
        mean_mse = F.mse_loss(s_fp32.mean(dim=0), t_fp32.mean(dim=0))
        std_mse = F.mse_loss(s_fp32.std(dim=0, unbiased=False), t_fp32.std(dim=0, unbiased=False))
        norm_mse = F.mse_loss(s_fp32.norm(dim=-1).mean(), t_fp32.norm(dim=-1).mean())
        moment_loss = mean_mse + std_mse + 0.1 * norm_mse

        n_pts = min(max_mmd_points, s_fp32.size(0), t_fp32.size(0))
        if n_pts >= 16:
            idx_s = torch.randperm(s_fp32.size(0), device=s_fp32.device)[:n_pts]
            idx_t = torch.randperm(t_fp32.size(0), device=t_fp32.device)[:n_pts]
            xs, xt = s_fp32[idx_s], t_fp32[idx_t]
            d_ss = torch.cdist(xs, xs).pow(2)
            d_tt = torch.cdist(xt, xt).pow(2)
            d_st = torch.cdist(xs, xt).pow(2)
            med = d_st.detach().median().clamp_min(1e-4)
            mmd = torch.tensor(0.0, device=s_fp32.device)
            for bw in (0.5, 1.0, 2.0):
                s2 = med * bw
                mmd = mmd + (
                    torch.exp(-d_ss / (2.0 * s2)).mean()
                    + torch.exp(-d_tt / (2.0 * s2)).mean()
                    - 2.0 * torch.exp(-d_st / (2.0 * s2)).mean()
                )
            mmd_loss = (mmd / 3.0).clamp_min(0.0)
        else:
            mmd_loss = torch.tensor(0.0, device=s_fp32.device)
        return moment_loss, mmd_loss

    def project_to_language_space(self, enc_hidden: torch.Tensor) -> torch.Tensor:
        return self.semantic_proj(enc_hidden)

    def forward(
        self,
        patches: torch.Tensor,
        target_wave: torch.Tensor,
        channel_ids: Optional[torch.Tensor] = None,
        patch_indices: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        grl_weight: float = 0.0,
        ref_text_ids: Optional[torch.Tensor] = None,
    ):
        recon_loss, enc_hidden, stats = self.autoencoder(
            patches, target_wave, channel_ids=channel_ids, patch_indices=patch_indices, valid_mask=valid_mask
        )
        aligned = self.semantic_proj(enc_hidden)
        active_aligned = aligned[valid_mask == True] if valid_mask is not None else aligned.reshape(-1, 768)

        rev_feats = GradientReversal.apply(active_aligned, grl_weight)
        sensor_logits = self.modality_discriminator(rev_feats)
        sensor_adv_loss = F.cross_entropy(
            sensor_logits, torch.zeros((sensor_logits.size(0),), dtype=torch.long, device=patches.device)
        )

        phase = "train" if self.training else "val"
        stats[f"{phase}/adv_loss"] = float(sensor_adv_loss.detach().item())
        stats[f"{phase}/sensor_norm"] = float(active_aligned.detach().float().norm(dim=-1).mean().item())

        if ref_text_ids is not None:
            text_embeds = self.frozen_text_embed(ref_text_ids).detach().reshape(-1, 768)
            text_logits = self.modality_discriminator(text_embeds)
            text_adv_loss = F.cross_entropy(
                text_logits, torch.ones((text_logits.size(0),), dtype=torch.long, device=patches.device)
            )
            moment_loss, mmd_loss = self._moment_and_mmd_loss(active_aligned, text_embeds)
            align_loss = 0.25 * (sensor_adv_loss + text_adv_loss) + 1.0 * moment_loss + 0.5 * mmd_loss

            with torch.no_grad():
                acc_s = (sensor_logits.argmax(dim=-1) == 0).float().mean().item()
                acc_t = (text_logits.argmax(dim=-1) == 1).float().mean().item()
            stats[f"{phase}/disc_acc"] = 0.5 * (acc_s + acc_t)
            stats[f"{phase}/moment_loss"] = float(moment_loss.detach().item())
            stats[f"{phase}/mmd_loss"] = float(mmd_loss.detach().item())
            return recon_loss, align_loss, stats

        return recon_loss, sensor_adv_loss, stats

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
