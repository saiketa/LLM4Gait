"""
Multimodal autoregressive decoder backbone for LLM4Gait.
Supports Flash Attention (PyTorch SDPA), custom block-causal sensor-text masks,
and clean weight initialization from HuggingFace GPT-2 checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class OptionalBiasLayerNorm(nn.Module):
    """Layer normalization supporting optional affine bias."""

    def __init__(self, hidden_dim: int, use_bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_dim))
        self.bias = nn.Parameter(torch.zeros(hidden_dim)) if use_bias else None

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(hidden, self.weight.shape, self.weight, self.bias, 1e-5)


class MaskedMultiHeadAttention(nn.Module):
    """Multi-head self-attention supporting causal, bidirectional, and custom boolean masks."""

    def __init__(self, cfg: "BackboneConfig"):
        super().__init__()
        assert cfg.hidden_dim % cfg.num_heads == 0
        self.num_heads = cfg.num_heads
        self.hidden_dim = cfg.hidden_dim
        self.head_dim = cfg.hidden_dim // cfg.num_heads
        self.dropout_rate = cfg.dropout_rate

        self.qkv_proj = nn.Linear(cfg.hidden_dim, 3 * cfg.hidden_dim, bias=cfg.use_bias)
        self.out_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=cfg.use_bias)
        self.attn_drop = nn.Dropout(cfg.dropout_rate)
        self.out_drop = nn.Dropout(cfg.dropout_rate)
        self.use_sdpa = hasattr(F, "scaled_dot_product_attention")
        if not self.use_sdpa:
            causal = torch.tril(torch.ones(cfg.max_context_len, cfg.max_context_len))
            self.register_buffer("causal_tril", causal.view(1, 1, cfg.max_context_len, cfg.max_context_len))

    def forward(self, hidden: torch.Tensor, attn_mask=None) -> torch.Tensor:
        bsz, seq_len, dim = hidden.size()
        q, k, v = self.qkv_proj(hidden).split(self.hidden_dim, dim=2)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_sdpa:
            drop_p = self.dropout_rate if self.training else 0.0
            if attn_mask is None:
                ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True)
            elif isinstance(attn_mask, str) and attn_mask == "bidirectional":
                ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=False)
            else:
                ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
        else:
            scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            if attn_mask is None:
                scores = scores.masked_fill(self.causal_tril[:, :, :seq_len, :seq_len] == 0, float("-inf"))
            elif not (isinstance(attn_mask, str) and attn_mask == "bidirectional"):
                scores = scores.masked_fill(attn_mask == 0, float("-inf"))
            probs = self.attn_drop(F.softmax(scores, dim=-1))
            ctx = probs @ v

        merged = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_drop(self.out_proj(merged))


class FeedForward(nn.Module):
    """Position-wise GELU feed-forward network."""

    def __init__(self, cfg: "BackboneConfig"):
        super().__init__()
        self.up_proj = nn.Linear(cfg.hidden_dim, 4 * cfg.hidden_dim, bias=cfg.use_bias)
        self.act = nn.GELU()
        self.down_proj = nn.Linear(4 * cfg.hidden_dim, cfg.hidden_dim, bias=cfg.use_bias)
        self.out_drop = nn.Dropout(cfg.dropout_rate)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.out_drop(self.down_proj(self.act(self.up_proj(hidden))))


class TransformerLayer(nn.Module):
    """Pre-norm Transformer block shared by sensor and multimodal language backbones."""

    def __init__(self, cfg: "BackboneConfig"):
        super().__init__()
        self.attn_norm = OptionalBiasLayerNorm(cfg.hidden_dim, use_bias=cfg.use_bias)
        self.self_attn = MaskedMultiHeadAttention(cfg)
        self.ffn_norm = OptionalBiasLayerNorm(cfg.hidden_dim, use_bias=cfg.use_bias)
        self.ffn = FeedForward(cfg)

    def forward(self, hidden: torch.Tensor, attn_mask=None) -> torch.Tensor:
        hidden = hidden + self.self_attn(self.attn_norm(hidden), attn_mask)
        hidden = hidden + self.ffn(self.ffn_norm(hidden))
        return hidden


@dataclass
class BackboneConfig:
    max_context_len: int = 1024
    text_vocab_size: int = 50304
    num_layers: int = 12
    num_heads: int = 12
    hidden_dim: int = 768
    dropout_rate: float = 0.0
    use_bias: bool = True


class MultimodalDecoderLM(nn.Module):
    """Decoder-only Transformer supporting pure text, pure sensor, and joint `[Sensor | Text]` streams."""

    def __init__(self, cfg: BackboneConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.text_vocab_size, cfg.hidden_dim)
        self.pos_embed = nn.Embedding(cfg.max_context_len, cfg.hidden_dim)
        self.embed_drop = nn.Dropout(cfg.dropout_rate)
        self.layers = nn.ModuleList([TransformerLayer(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = OptionalBiasLayerNorm(cfg.hidden_dim, use_bias=cfg.use_bias)
        self.output_head = nn.Linear(cfg.hidden_dim, cfg.text_vocab_size, bias=False)
        self.token_embed.weight = self.output_head.weight

        self.apply(self._reset_parameters)
        for name, param in self.named_parameters():
            if name.endswith("self_attn.out_proj.weight") or name.endswith("ffn.down_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * cfg.num_layers))

    def _reset_parameters(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, exclude_pos_embed: bool = True) -> int:
        total = sum(p.numel() for p in self.parameters())
        if exclude_pos_embed:
            total -= self.pos_embed.weight.numel()
        return total

    def forward(
        self,
        sensor_embeds: Optional[torch.Tensor] = None,
        sensor_targets: Optional[torch.Tensor] = None,
        text_ids: Optional[torch.Tensor] = None,
        text_targets: Optional[torch.Tensor] = None,
        sensor_step_ids: Optional[torch.Tensor] = None,
        sensor_attn_mask=None,
        joint_attn_mask=None,
        return_hidden: bool = False,
    ):
        if sensor_embeds is not None and text_ids is None:
            hidden = sensor_embeds + self.pos_embed(sensor_step_ids)
            active_mask = sensor_attn_mask
            targets = (sensor_targets + self.cfg.text_vocab_size) if sensor_targets is not None else None
        elif text_ids is not None and sensor_embeds is None:
            seq_len = text_ids.size(1)
            assert seq_len <= self.cfg.max_context_len, f"Text length {seq_len} > {self.cfg.max_context_len}"
            pos_ids = torch.arange(0, seq_len, dtype=torch.long, device=text_ids.device)
            hidden = self.token_embed(text_ids) + self.pos_embed(pos_ids)
            active_mask = None
            targets = text_targets
        elif sensor_embeds is not None and text_ids is not None:
            sensor_h = sensor_embeds + self.pos_embed(sensor_step_ids)
            seq_len = text_ids.size(1)
            assert seq_len <= self.cfg.max_context_len, f"Text length {seq_len} > {self.cfg.max_context_len}"
            max_step = torch.max(sensor_step_ids)
            text_pos = torch.arange(max_step + 1, max_step + 1 + seq_len, dtype=torch.long, device=sensor_embeds.device)
            text_h = self.token_embed(text_ids) + self.pos_embed(text_pos)
            hidden = torch.cat((sensor_h, text_h), dim=1)
            active_mask = joint_attn_mask
            if sensor_targets is None or text_targets is None:
                targets = None
            else:
                targets = torch.cat((sensor_targets + self.cfg.text_vocab_size, text_targets), dim=-1)
        else:
            raise ValueError("Provide at least one of `sensor_embeds` or `text_ids`.")

        hidden = self.embed_drop(hidden)
        for layer in self.layers:
            hidden = layer(hidden, active_mask)
        hidden = self.final_norm(hidden)

        if return_hidden:
            return hidden

        if targets is not None:
            logits = self.output_head(hidden)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            with torch.no_grad():
                pred_ids = logits.argmax(dim=-1)
                active = targets.ne(-1)
                denom = max(1, int(active.long().sum().item()))
                acc = ((pred_ids == targets) & active).float().sum() / denom
            return logits, loss, acc

        last_logits = self.output_head(hidden[:, [-1], :])
        return last_logits, None, None

    def resize_token_embeddings(self, new_vocab_size: int) -> None:
        assert new_vocab_size >= self.cfg.text_vocab_size
        resized = nn.Embedding(new_vocab_size, self.cfg.hidden_dim)
        with torch.no_grad():
            resized.weight[: self.cfg.text_vocab_size].copy_(self.token_embed.weight)
        self.token_embed = resized
        self.cfg.text_vocab_size = new_vocab_size

    def expand_output_head(self, total_vocab_size: int) -> None:
        assert total_vocab_size >= self.cfg.text_vocab_size
        expanded = nn.Linear(self.cfg.hidden_dim, total_vocab_size, bias=False)
        with torch.no_grad():
            cur_rows = self.output_head.weight.shape[0]
            expanded.weight[:cur_rows].copy_(self.output_head.weight)
        self.output_head = expanded

    @classmethod
    def from_hf_gpt2(
        cls,
        arch_name: str = "gpt2",
        dropout_rate: float = 0.0,
        local_weights_dir: Optional[str] = None,
    ) -> "MultimodalDecoderLM":
        presets: Dict[str, Dict[str, int]] = {
            "gpt2": dict(num_layers=12, num_heads=12, hidden_dim=768),
            "gpt2-medium": dict(num_layers=24, num_heads=16, hidden_dim=1024),
            "gpt2-large": dict(num_layers=36, num_heads=20, hidden_dim=1280),
            "gpt2-xl": dict(num_layers=48, num_heads=25, hidden_dim=1600),
        }
        if arch_name not in presets:
            raise ValueError(f"Unsupported arch_name='{arch_name}'. Choose from {list(presets.keys())}.")

        from transformers import GPT2LMHeadModel

        cfg = BackboneConfig(
            max_context_len=1024,
            text_vocab_size=50257,
            dropout_rate=dropout_rate,
            use_bias=True,
            **presets[arch_name],
        )
        backbone = cls(cfg)
        source = local_weights_dir if local_weights_dir else arch_name
        hf_state = GPT2LMHeadModel.from_pretrained(source).state_dict()

        with torch.no_grad():
            backbone.token_embed.weight.copy_(hf_state["transformer.wte.weight"])
            backbone.pos_embed.weight.copy_(hf_state["transformer.wpe.weight"])
            backbone.final_norm.weight.copy_(hf_state["transformer.ln_f.weight"])
            backbone.final_norm.bias.copy_(hf_state["transformer.ln_f.bias"])
            for idx, layer in enumerate(backbone.layers):
                p = f"transformer.h.{idx}"
                layer.attn_norm.weight.copy_(hf_state[f"{p}.ln_1.weight"])
                layer.attn_norm.bias.copy_(hf_state[f"{p}.ln_1.bias"])
                layer.self_attn.qkv_proj.weight.copy_(hf_state[f"{p}.attn.c_attn.weight"].t())
                layer.self_attn.qkv_proj.bias.copy_(hf_state[f"{p}.attn.c_attn.bias"])
                layer.self_attn.out_proj.weight.copy_(hf_state[f"{p}.attn.c_proj.weight"].t())
                layer.self_attn.out_proj.bias.copy_(hf_state[f"{p}.attn.c_proj.bias"])
                layer.ffn_norm.weight.copy_(hf_state[f"{p}.ln_2.weight"])
                layer.ffn_norm.bias.copy_(hf_state[f"{p}.ln_2.bias"])
                layer.ffn.up_proj.weight.copy_(hf_state[f"{p}.mlp.c_fc.weight"].t())
                layer.ffn.up_proj.bias.copy_(hf_state[f"{p}.mlp.c_fc.bias"])
                layer.ffn.down_proj.weight.copy_(hf_state[f"{p}.mlp.c_proj.weight"].t())
                layer.ffn.down_proj.bias.copy_(hf_state[f"{p}.mlp.c_proj.bias"])

        return backbone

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
