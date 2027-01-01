"""
Distributed/AMP runtime setup, cosine LR scheduling, atomic checkpoint persistence,
and Subject-Aware Synchronized Convergence (SASC) budget computation for LLM4Gait.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.distributed import destroy_process_group, init_process_group


@dataclass
class ExecutionContext:
    distributed: bool
    rank: int
    local_rank: int
    world_size: int
    is_main_rank: bool
    device: str
    device_kind: str
    amp_dtype: str
    amp_scope: object


def setup_execution(seed: int = 1337) -> ExecutionContext:
    """Initialize single-device or multi-GPU DDP runtime and AMP precision."""
    distributed = int(os.environ.get("RANK", -1)) != -1
    if distributed:
        init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
        is_main_rank = rank == 0
        seed_shift = rank
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rank = 0
        local_rank = 0
        world_size = 1
        is_main_rank = True
        seed_shift = 0

    if torch.cuda.is_available():
        cc_major = torch.cuda.get_device_capability(0)[0]
        amp_dtype = "bfloat16" if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else "float16"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        amp_dtype = "float32"

    torch.manual_seed(seed + seed_shift)
    np.random.seed(seed + seed_shift)

    device_kind = "cuda" if "cuda" in device else "cpu"
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[amp_dtype]
    amp_scope = nullcontext() if device_kind == "cpu" else torch.amp.autocast(device_type=device_kind, dtype=torch_dtype)

    return ExecutionContext(
        distributed=distributed,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        is_main_rank=is_main_rank,
        device=device,
        device_kind=device_kind,
        amp_dtype=amp_dtype,
        amp_scope=amp_scope,
    )


def teardown_execution(ctx: ExecutionContext) -> None:
    if ctx.distributed:
        destroy_process_group()


def build_cosine_lr_schedule(
    peak_lr: float,
    floor_lr: float,
    num_epochs: int,
    steps_per_epoch: int,
    warmup_epochs: int = 0,
    warmup_init_lr: float = 0.0,
    warmup_steps: int = -1,
) -> np.ndarray:
    """Linear warmup followed by cosine decay learning rate array."""
    total_steps = max(1, num_epochs * max(1, steps_per_epoch))
    n_warmup = (
        min(warmup_steps, total_steps)
        if warmup_steps > 0
        else min(warmup_epochs * max(1, steps_per_epoch), total_steps)
    )
    ramp = np.linspace(warmup_init_lr, peak_lr, n_warmup) if n_warmup > 0 else np.array([], dtype=np.float64)
    decay_steps = total_steps - n_warmup
    if decay_steps > 0:
        grid = np.arange(decay_steps)
        cosine = floor_lr + 0.5 * (peak_lr - floor_lr) * (1.0 + np.cos(math.pi * grid / decay_steps))
        return np.concatenate((ramp, cosine))
    return ramp


def save_checkpoint_atomic(payload: dict, target_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    staging = f"{target_path}.tmp.{os.getpid()}"
    torch.save(payload, staging)
    os.replace(staging, target_path)


def load_weights_payload(checkpoint_path: str) -> dict:
    """Load either a `.safetensors` pure-weight file or a `.pt` training checkpoint."""
    if checkpoint_path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return {"model": load_file(checkpoint_path, device="cpu")}
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(loaded, dict) and "model" in loaded:
        return loaded
    return {"model": loaded}


def to_json_safe(obj):
    if isinstance(obj, dict):
        return {k: to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else round(val, 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def locate_pretrained_lm(arch_name: str, local_root: Optional[str] = None) -> str:
    if local_root:
        cand = os.path.join(local_root, arch_name)
        if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "config.json")):
            return cand
    return arch_name


def plan_sasc_epoch_budgets(
    task_ids: Sequence[str],
    task_sizes: Sequence[int],
    task_subject_counts: Sequence[int],
    num_epochs: int,
    min_passes: float = 1.8,
    subject_ref: float = 50.0,
    window_ref: float = 50000.0,
    ramp_exponent: float = 1.5,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, List[float]]]:
    """Compute SASC-Sampling per-task pass budgets `P_max` and back-loaded epoch draw schedules."""
    pass_caps: Dict[str, float] = {}
    backload_gamma: Dict[str, float] = {}
    epoch_draws: Dict[str, List[float]] = {}
    total_ep = max(1, int(num_epochs))

    for tid, n_win, n_subj in zip(task_ids, task_sizes, task_subject_counts):
        win_factor = min(1.0, math.sqrt(max(1.0, float(n_win)) / float(window_ref)))
        subj_factor = min(1.0, math.sqrt(max(1.0, float(n_subj)) / float(subject_ref)))
        diversity = 0.65 * win_factor + 0.35 * subj_factor
        p_cap = min(
            float(total_ep),
            max(float(min_passes), float(min_passes) + (float(total_ep) - float(min_passes)) * (diversity ** 1.4)),
        )
        gamma = max(0.0, 1.0 - p_cap / float(total_ep))
        pass_caps[tid] = p_cap
        backload_gamma[tid] = gamma

        curve = [(ep + 1.0) ** (float(ramp_exponent) * gamma) for ep in range(total_ep)]
        norm = max(1e-12, sum(curve))
        epoch_draws[tid] = [p_cap * float(n_win) * (c / norm) for c in curve]

    return pass_caps, backload_gamma, epoch_draws
