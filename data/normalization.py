"""
Physical-unit inertial normalization, non-overlapping patch tokenization,
placement-agnostic channel indexing, and block-causal attention mask construction.
"""

from __future__ import annotations

from typing import List, Tuple

from einops import rearrange
import numpy as np
import torch

from configs.tasks import AXIS_SCALE_FACTORS, CLIP_BOUND, MAX_SENSOR_TOKENS, PATCH_SAMPLES

_SCALE_ARRAY = np.asarray(AXIS_SCALE_FACTORS, dtype=np.float32)  # (6,)
PAD_AXIS_ID: int = 6


def scale_inertial_window(raw_window: np.ndarray) -> np.ndarray:
    """Apply fixed physical-unit scaling to a `(T, 6)` inertial signal window.

    - Accelerometer `[ax, ay, az]` (m/s^2) divided by `9.80665` (-> g).
    - Gyroscope     `[gx, gy, gz]` (rad/s) divided by `3.0`.
    - Non-finite values replaced with `0.0` and clipped to `[-20.0, 20.0]`.
    """
    arr = np.asarray(raw_window, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"Expected single-sensor window with shape (T, 6), got {arr.shape}")
    normed = arr / _SCALE_ARRAY[None, :]
    normed = np.nan_to_num(normed, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(normed, -CLIP_BOUND, CLIP_BOUND)


def make_channel_indices(
    active_axes: List[int],
    num_steps: int,
    max_tokens: int,
    channel_mode: str = "none",
) -> torch.Tensor:
    """Create placement-agnostic channel IDs of length `max_tokens`.

    - `channel_mode == "none"`: all zeros (placement- and axis-agnostic embeddings).
    - `channel_mode == "axis_only"`: raw axis index `0..5` with padding ID `6`.
    """
    valid_count = min(len(active_axes) * num_steps, max_tokens)
    if channel_mode == "none":
        return torch.zeros((max_tokens,), dtype=torch.long)
    if channel_mode == "axis_only":
        ids = (list(active_axes) * num_steps)[:valid_count]
        ids.extend([PAD_AXIS_ID] * (max_tokens - valid_count))
        return torch.tensor(ids, dtype=torch.long)
    raise ValueError(f"Unsupported channel_mode='{channel_mode}'. Choose 'none' or 'axis_only'.")


def make_block_causal_sensor_mask(
    max_tokens: int, num_steps: int, active_count: int, valid_count: int
) -> torch.Tensor:
    """Construct block-causal attention mask `(1, max_tokens, max_tokens)` for sensor tokens.

    Axes sharing the same temporal patch attend bidirectionally to one another, while
    future temporal patches and padded positions remain masked out.
    """
    attn = torch.tril(torch.ones((max_tokens, max_tokens), dtype=torch.bool)).unsqueeze(0)
    for step_idx in range(num_steps):
        lo = step_idx * active_count
        hi = min((step_idx + 1) * active_count, max_tokens)
        attn[:, lo:hi, lo:hi] = True
    attn[:, :, valid_count:] = False
    return attn


def make_joint_causal_mask(
    sensor_len: int,
    text_len: int,
    num_steps: int,
    active_count: int,
    valid_sensor_len: int,
) -> torch.Tensor:
    """Construct joint `[Sensor | Text]` block-causal attention mask."""
    total_len = sensor_len + text_len
    attn = torch.tril(torch.ones((total_len, total_len), dtype=torch.bool)).unsqueeze(0)
    for step_idx in range(num_steps):
        lo = step_idx * active_count
        hi = min((step_idx + 1) * active_count, sensor_len)
        attn[:, lo:hi, lo:hi] = True
    attn[:, :, valid_sensor_len:sensor_len] = False
    return attn


def patchify_inertial_window(
    raw_window: np.ndarray,
    axis_mask: np.ndarray | None = None,
    patch_samples: int = PATCH_SAMPLES,
    max_tokens: int = MAX_SENSOR_TOKENS,
    channel_mode: str = "none",
    with_causal_mask: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """Normalize a `(T, 6)` IMU window and pack active axes into `(max_tokens, patch_samples)`.

    Returns:
        - `with_causal_mask=False`: `(patches, channel_ids, patch_indices, valid_mask)`
        - `with_causal_mask=True`:  `(patches, channel_ids, patch_indices, valid_mask, causal_mask, active_count, valid_count)`
    """
    normed = scale_inertial_window(raw_window)
    seq_len = normed.shape[0]
    if seq_len % patch_samples != 0:
        raise ValueError(f"Window length {seq_len} must be divisible by patch_samples={patch_samples}")

    if axis_mask is None:
        active_axes = [0, 1, 2, 3, 4, 5]
    else:
        mask_vec = np.asarray(axis_mask, dtype=np.uint8).reshape(-1)
        active_axes = [c for c in range(min(6, len(mask_vec))) if mask_vec[c] > 0]
        if not active_axes:
            active_axes = [0, 1, 2]

    signal_ct = np.ascontiguousarray(normed[:, active_axes].T, dtype=np.float32)
    active_count = len(active_axes)
    num_steps = seq_len // patch_samples

    packed = rearrange(torch.from_numpy(signal_ct), "c (s p) -> (s c) p", p=patch_samples)
    if packed.size(0) > max_tokens:
        num_steps = max(1, max_tokens // active_count)
        packed = packed[: num_steps * active_count]

    valid_count = packed.size(0)
    patches = torch.zeros((max_tokens, patch_samples), dtype=torch.float32)
    patches[:valid_count] = packed

    channel_ids = make_channel_indices(active_axes, num_steps, max_tokens, channel_mode=channel_mode)

    step_ids = [s_idx for s_idx in range(num_steps) for _ in range(active_count)]
    step_ids.extend([0] * (max_tokens - valid_count))
    patch_indices = torch.tensor(step_ids, dtype=torch.long)

    valid_mask = torch.zeros((max_tokens,), dtype=torch.bool)
    valid_mask[:valid_count] = True

    if with_causal_mask:
        causal_mask = make_block_causal_sensor_mask(max_tokens, num_steps, active_count, valid_count)
        return patches, channel_ids, patch_indices, valid_mask, causal_mask, active_count, valid_count

    return patches, channel_ids, patch_indices, valid_mask
