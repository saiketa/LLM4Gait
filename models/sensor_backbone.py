"""
Sensor Transformer encoder/decoder backbone with convolutional temporal patch embedding
for LLM4Gait (100 Hz IMU windows, 16-sample patches = 0.16 s/patch).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

from einops import rearrange
import torch
import torch.nn as nn

from models.language_backbone import BackboneConfig, TransformerLayer


class PatchConvEmbed(nn.Module):
    """3-stage temporal convolutional stem mapping IMU patches `[B, N, P]` to `[B, N, D]`."""

    def __init__(
        self,
        in_channels: int = 1,
        conv_channels: int = 16,
        patch_samples: int = 16,
        hidden_dim: int = 768,
        stem_stride: int = 2,
    ):
        super().__init__()
        kernel_w = 15
        pad_w = 7
        self.patch_samples = patch_samples

        self.stem_conv1 = nn.Conv2d(
            in_channels, conv_channels, kernel_size=(1, kernel_w), stride=(1, stem_stride), padding=(0, pad_w)
        )
        self.stem_norm1 = nn.GroupNorm(min(4, conv_channels), conv_channels)
        self.stem_act1 = nn.GELU()

        self.stem_conv2 = nn.Conv2d(conv_channels, conv_channels, kernel_size=(1, 3), padding=(0, 1))
        self.stem_norm2 = nn.GroupNorm(min(4, conv_channels), conv_channels)
        self.stem_act2 = nn.GELU()

        self.stem_conv3 = nn.Conv2d(conv_channels, conv_channels, kernel_size=(1, 3), padding=(0, 1))
        self.stem_norm3 = nn.GroupNorm(min(4, conv_channels), conv_channels)
        self.stem_act3 = nn.GELU()

        out_steps = (patch_samples + 2 * pad_w - kernel_w) // stem_stride + 1
        self.out_proj = nn.Sequential(
            nn.Linear(out_steps * conv_channels, hidden_dim),
            nn.GELU(),
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        feat = patches.unsqueeze(1)
        feat = self.stem_act1(self.stem_norm1(self.stem_conv1(feat)))
        feat = self.stem_act2(self.stem_norm2(self.stem_conv2(feat)))
        feat = self.stem_act3(self.stem_norm3(self.stem_conv3(feat)))
        flat = rearrange(feat, "b c n t -> b n (t c)")
        return self.out_proj(flat)


@dataclass
class SensorTransformerConfig:
    max_seq_len: int = 1024
    patch_samples: int = 16
    stem_stride: int = 2
    in_channels: int = 1
    conv_channels: int = 16
    max_channel_vocab: int = 256
    max_patch_steps: int = 64
    num_layers: int = 12
    num_heads: int = 12
    hidden_dim: int = 768
    dropout_rate: float = 0.0
    use_bias: bool = False


class SensorTransformer(nn.Module):
    """Bidirectional Transformer used for the Stage-1 IMU encoder and reconstruction decoder."""

    def __init__(self, cfg: SensorTransformerConfig):
        super().__init__()
        self.cfg = cfg

        if cfg.in_channels == 1:
            self.input_embed: nn.Module = PatchConvEmbed(
                in_channels=1,
                conv_channels=cfg.conv_channels,
                patch_samples=cfg.patch_samples,
                hidden_dim=cfg.hidden_dim,
                stem_stride=cfg.stem_stride,
            )
        else:
            self.input_embed = nn.Linear(cfg.in_channels, cfg.hidden_dim)

        self.channel_embedding = nn.Embedding(cfg.max_channel_vocab, cfg.hidden_dim)
        self.temporal_embedding = nn.Embedding(cfg.max_patch_steps, cfg.hidden_dim)
        self.embed_dropout = nn.Dropout(p=cfg.dropout_rate)

        layer_cfg = BackboneConfig(
            max_context_len=cfg.max_seq_len,
            text_vocab_size=1,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            hidden_dim=cfg.hidden_dim,
            dropout_rate=cfg.dropout_rate,
            use_bias=cfg.use_bias,
        )
        self.layers = nn.ModuleList([TransformerLayer(layer_cfg) for _ in range(cfg.num_layers)])
        self.final_norm = nn.LayerNorm(cfg.hidden_dim, eps=1e-6)

        self.apply(self._init_module)
        self._rescale_residual_projections()

    def _rescale_residual_projections(self) -> None:
        for depth, layer in enumerate(self.layers, start=1):
            factor = math.sqrt(2.0 * depth)
            layer.self_attn.out_proj.weight.data.div_(factor)
            layer.ffn.down_proj.weight.data.div_(factor)

    @staticmethod
    def _init_module(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0.0)
            nn.init.constant_(module.weight, 1.0)

    def encode_tokens(
        self,
        tokens: torch.Tensor,
        channel_ids: Optional[torch.Tensor] = None,
        patch_indices: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden = self.input_embed(tokens)
        if channel_ids is not None:
            hidden = hidden + self.channel_embedding(channel_ids)
        if patch_indices is not None:
            hidden = hidden + self.temporal_embedding(patch_indices)

        hidden = self.embed_dropout(hidden)
        for layer in self.layers:
            hidden = layer(hidden, attn_mask)
        return self.final_norm(hidden)

    def forward(
        self,
        tokens: torch.Tensor,
        channel_ids: Optional[torch.Tensor] = None,
        patch_indices: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        pool_tokens: bool = False,
    ) -> torch.Tensor:
        hidden = self.encode_tokens(tokens, channel_ids=channel_ids, patch_indices=patch_indices, attn_mask=attn_mask)
        return hidden.mean(dim=1) if pool_tokens else hidden
