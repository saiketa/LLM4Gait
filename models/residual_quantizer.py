"""
Multi-stage Residual EMA Vector Quantizer with Rotation Trick for LLM4Gait.

Stage 0 operates on unit-sphere shape directions; stages 1..K-1 quantize successive
continuous residuals using K-means initialization, EMA updates, dead-code recycling,
and angle-preserving Householder rotation gradients.
"""

from __future__ import annotations

from typing import Tuple

from einops import rearrange, repeat
import torch
import torch.nn as nn
import torch.nn.functional as F


def unit_normalize(tensor: torch.Tensor) -> torch.Tensor:
    return F.normalize(tensor, p=2, dim=-1)


def random_subsample(vectors: torch.Tensor, count: int) -> torch.Tensor:
    n_avail, dev = vectors.shape[0], vectors.device
    if n_avail >= count:
        idx = torch.randperm(n_avail, device=dev)[:count]
    else:
        idx = torch.randint(0, n_avail, (count,), device=dev)
    return vectors[idx]


def run_kmeans(
    vectors: torch.Tensor, num_centroids: int, num_steps: int = 10, spherical: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    dim, dtype = vectors.shape[-1], vectors.dtype
    centroids = random_subsample(vectors, num_centroids)

    for _ in range(num_steps):
        if spherical:
            similarity = vectors @ centroids.t()
        else:
            delta = rearrange(vectors, "n d -> n () d") - rearrange(centroids, "k d -> () k d")
            similarity = -(delta ** 2).sum(dim=-1)

        assign = similarity.max(dim=-1).indices
        counts = torch.bincount(assign, minlength=num_centroids)
        empty = counts == 0
        safe_counts = counts.masked_fill(empty, 1)

        updated = assign.new_zeros(num_centroids, dim, dtype=dtype)
        updated.scatter_add_(0, repeat(assign, "n -> n d", d=dim), vectors)
        updated = updated / safe_counts[..., None]
        if spherical:
            updated = unit_normalize(updated)
        centroids = torch.where(empty[..., None], centroids, updated)

    return centroids, counts


def apply_rotation_trick(enc_vec: torch.Tensor, quant_vec: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Householder rotation + rescaling gradient estimator (Fifty et al., ICLR 2025)."""
    enc_norm = enc_vec.norm(dim=-1, keepdim=True)
    quant_norm = quant_vec.norm(dim=-1, keepdim=True)

    enc_dir = enc_vec / enc_norm.clamp_min(eps)
    quant_dir = quant_vec / quant_norm.clamp_min(eps)

    mid = enc_dir + quant_dir
    mid_norm = mid.norm(dim=-1, keepdim=True)
    reflect_axis = mid / mid_norm.clamp_min(eps)
    scale = quant_norm / enc_norm.clamp_min(eps)

    r_sg = reflect_axis.detach()
    e_sg = enc_dir.detach()
    q_sg = quant_dir.detach()
    s_sg = scale.detach()

    proj_r = (r_sg * enc_vec).sum(dim=-1, keepdim=True)
    proj_e = (e_sg * enc_vec).sum(dim=-1, keepdim=True)
    rotated = s_sg * (enc_vec - 2.0 * proj_r * r_sg + 2.0 * proj_e * q_sg)

    fallback_ste = enc_vec + (quant_vec - enc_vec).detach()
    valid = (enc_norm > eps) & (quant_norm > eps) & (mid_norm > 1e-3)
    return torch.where(valid, rotated, fallback_ste)


class EMACodebookStage(nn.Module):
    """Single residual EMA codebook stage with K-means init and dead-code recycling."""

    def __init__(
        self,
        vocab_size: int = 1024,
        dim: int = 128,
        commit_weight: float = 0.25,
        ema_decay: float = 0.99,
        laplace_eps: float = 1e-5,
        spherical: bool = False,
        rotation_trick: bool = True,
        expiry_threshold: float = 0.25,
        recycle_dead_codes: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.commit_weight = commit_weight
        self.ema_decay = ema_decay
        self.laplace_eps = laplace_eps
        self.spherical = spherical
        self.rotation_trick = rotation_trick
        self.expiry_threshold = expiry_threshold
        self.recycle_dead_codes = recycle_dead_codes

        self.register_buffer("codebook", torch.zeros(vocab_size, dim))
        self.register_buffer("ema_counts", torch.zeros(vocab_size))
        self.register_buffer("ema_sum", torch.zeros(vocab_size, dim))
        self.register_buffer("is_initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("update_steps", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _initialize_from_batch(self, flat_latents: torch.Tensor) -> None:
        if bool(self.is_initialized.item()):
            return
        pool = random_subsample(flat_latents, min(flat_latents.size(0), 16384))
        centers, counts = run_kmeans(pool, self.vocab_size, num_steps=10, spherical=self.spherical)
        if self.spherical:
            centers = unit_normalize(centers)
        self.codebook.copy_(centers)
        self.ema_counts.copy_(counts.float().clamp_min(1.0))
        self.ema_sum.copy_(centers * self.ema_counts.unsqueeze(1))
        self.is_initialized.fill_(True)

    @torch.no_grad()
    def _recycle_unused(self, flat_latents: torch.Tensor) -> None:
        if not self.recycle_dead_codes or self.update_steps.item() < 20 or flat_latents.size(0) == 0:
            return
        stale_mask = self.ema_counts < self.expiry_threshold
        num_stale = int(stale_mask.sum().item())
        if num_stale == 0:
            return
        max_repl = max(1, self.vocab_size // 10)
        stale_ids = torch.nonzero(stale_mask, as_tuple=False).squeeze(-1)
        if stale_ids.numel() > max_repl:
            perm = torch.randperm(stale_ids.numel(), device=stale_ids.device)[:max_repl]
            stale_ids = stale_ids[perm]
            num_stale = max_repl
        fresh = random_subsample(flat_latents.detach(), num_stale) + 1e-3 * torch.randn(
            (num_stale, self.dim), device=flat_latents.device, dtype=flat_latents.dtype
        )
        if self.spherical:
            fresh = unit_normalize(fresh)
        self.codebook[stale_ids] = fresh
        self.ema_counts[stale_ids] = 1.0
        self.ema_sum[stale_ids] = fresh

    def forward(self, residual: torch.Tensor):
        orig_shape = residual.shape
        x_fp32 = unit_normalize(residual.float()) if self.spherical else residual.float()
        flat_x = x_fp32.reshape(-1, self.dim)

        self._initialize_from_batch(flat_x)

        table = self.codebook.float()
        sq_dist = (
            flat_x.pow(2).sum(dim=1, keepdim=True)
            + table.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * torch.matmul(flat_x, table.t())
        )
        code_ids = torch.argmin(sq_dist, dim=1)
        quant_flat = F.embedding(code_ids, table)

        if self.training:
            with torch.no_grad():
                one_hot = F.one_hot(code_ids, self.vocab_size).type_as(flat_x)
                batch_counts = one_hot.sum(dim=0)
                batch_sum = torch.matmul(one_hot.t(), flat_x)

                self.ema_counts.mul_(self.ema_decay).add_(batch_counts, alpha=1.0 - self.ema_decay)
                self.ema_sum.mul_(self.ema_decay).add_(batch_sum, alpha=1.0 - self.ema_decay)

                total = self.ema_counts.sum().clamp_min(1.0)
                smoothed = (self.ema_counts + self.laplace_eps) / (total + self.vocab_size * self.laplace_eps) * total
                updated_table = self.ema_sum / smoothed.unsqueeze(1).clamp_min(self.laplace_eps)
                if self.spherical:
                    updated_table = unit_normalize(updated_table)
                self.codebook.copy_(updated_table)
                self.update_steps.add_(1)
                self._recycle_unused(flat_x)

        commit_loss = self.commit_weight * F.mse_loss(flat_x, quant_flat.detach())
        if self.rotation_trick:
            straight_flat = apply_rotation_trick(flat_x, quant_flat)
        else:
            straight_flat = flat_x + (quant_flat - flat_x).detach()

        return straight_flat.view(orig_shape), commit_loss, code_ids, quant_flat.detach().view(orig_shape)


class ResidualVectorQuantizer(nn.Module):
    """K-level Residual Vector Quantizer (Residual Subtraction + Residual Summation)."""

    def __init__(
        self,
        vocab_size: int = 1024,
        dim: int = 128,
        num_stages: int = 4,
        commit_weight: float = 0.25,
        ema_decay: float = 0.99,
        rotation_trick: bool = True,
        stage_dropout_prob: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.num_stages = num_stages
        self.stage_dropout_prob = stage_dropout_prob

        self.stages = nn.ModuleList(
            [
                EMACodebookStage(
                    vocab_size=vocab_size,
                    dim=dim,
                    commit_weight=commit_weight,
                    ema_decay=ema_decay,
                    spherical=(stage_idx == 0),
                    rotation_trick=rotation_trick,
                )
                for stage_idx in range(num_stages)
            ]
        )

    def forward(self, unit_shape: torch.Tensor):
        orig_dtype = unit_shape.dtype
        dev_kind = unit_shape.device.type if unit_shape.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_kind, enabled=False):
            residual = unit_shape.float()
            quantized_sum = torch.zeros_like(residual)
            commit_total = residual.new_tensor(0.0)
            stage_codes = []

            active_stages = self.num_stages
            if self.training and self.stage_dropout_prob > 0.0 and self.num_stages > 1:
                if torch.rand(1, device=unit_shape.device).item() < self.stage_dropout_prob:
                    active_stages = int(torch.randint(1, self.num_stages + 1, (1,), device=unit_shape.device).item())

            for k, stage in enumerate(self.stages):
                q_straight, stage_commit, code_k, q_detached = stage(residual)
                stage_codes.append(code_k)
                if k < active_stages:
                    quantized_sum = quantized_sum + q_straight  # Residual Summation
                    commit_total = commit_total + stage_commit
                residual = residual - q_detached  # Residual Subtraction

            commit_total = commit_total / float(active_stages)
            all_codes = torch.stack(stage_codes, dim=-1)

        return quantized_sum.to(orig_dtype), commit_total, all_codes
