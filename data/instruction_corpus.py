"""
Direct-read downstream instruction datasets for the 8 LLM4Gait benchmark tasks:
  1. ltmm_daily      (Walking Detection, binary)
  2. gstride         (Frailty Assessment, 3-class)
  3. clinical_gait   (Clinical Gait Diagnosis, 8-class)
  4. duo_gait        (Physical Fatigue Detection, binary)
  5. sisfall         (Acute Fall Detection, binary)
  6. mjff_levodopa   (Motor Symptom Detection, binary)
  7. camargo         (Locomotion Mode Classification, 4-class)
  8. fog_star        (Freezing of Gait Temporal Localization, plain-text spans)

Reads pre-split `.npz` files directly without runtime splitting or data-side preprocessing.
"""

from __future__ import annotations

from collections import OrderedDict
import glob
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tiktoken
import torch
from torch.utils.data import Dataset

from configs.tasks import (
    EOS_TOKEN_ID,
    MAX_SENSOR_TOKENS,
    MODALITY_SEP_ID,
    PATCH_SAMPLES,
    TaskDefinition,
    select_benchmark_tasks,
)
from data.normalization import make_joint_causal_mask, patchify_inertial_window


def locate_split_archives(benchmark_dir: str | Path, spec: TaskDefinition, split: str) -> List[str]:
    """Locate pre-split `.npz` archive(s) for `(spec, split)` under `benchmark_dir`."""
    root = Path(benchmark_dir)
    candidates = (spec.slug,) + spec.dir_aliases

    for name in candidates:
        task_root = root / name
        sub_dir = task_root / split
        if sub_dir.is_dir():
            found = sorted(glob.glob(str(sub_dir / "*.npz")))
            if found:
                return found
        if task_root.is_dir():
            exact = task_root / f"{split}.npz"
            if exact.is_file():
                return [str(exact)]
            sharded = sorted(glob.glob(str(task_root / f"{split}_part*.npz")))
            if sharded:
                return sharded
        flat_exact = root / f"{name}_{split}.npz"
        if flat_exact.is_file():
            return [str(flat_exact)]
        flat_sharded = sorted(glob.glob(str(root / f"{name}_{split}_part*.npz")))
        if flat_sharded:
            return flat_sharded

    raise FileNotFoundError(
        f"No pre-split .npz files found for task='{spec.slug}' split='{split}' under '{benchmark_dir}'. "
        f"Expected e.g. '{root / spec.slug / f'{split}.npz'}'."
    )


class GaitInstructionDataset(Dataset):
    """Unified placement-agnostic instruction dataset for any of the 8 LLM4Gait tasks."""

    def __init__(
        self,
        archive_paths: List[str],
        spec: TaskDefinition,
        eval_mode: bool = False,
        patch_samples: int = PATCH_SAMPLES,
        max_sensor_tokens: int = MAX_SENSOR_TOKENS,
        max_text_tokens: int = 160,
        channel_mode: str = "none",
        shard_cache_size: int = 4,
    ):
        super().__init__()
        self.spec = spec
        self.task_type = spec.task_type
        self.eval_mode = eval_mode
        self.patch_samples = patch_samples
        self.max_sensor_tokens = max_sensor_tokens
        self.max_text_tokens = max_text_tokens
        self.channel_mode = channel_mode
        self.shard_cache_size = max(1, shard_cache_size)
        self.bpe = tiktoken.get_encoding("gpt2")

        self.shard_files: List[str] = []
        self.axis_masks: List[np.ndarray] = []

        shard_chunks: List[np.ndarray] = []
        row_chunks: List[np.ndarray] = []
        label_chunks: List[np.ndarray] = []
        subject_chunks: List[np.ndarray] = []
        all_have_subjects = True

        for fpath in sorted(archive_paths):
            with np.load(fpath, allow_pickle=False) as archive:
                if "X" not in archive.files:
                    raise KeyError(f"Missing 'X' in {fpath}")
                if spec.target_field not in archive.files:
                    raise KeyError(f"Missing target array '{spec.target_field}' in {fpath}")
                raw_targets = archive[spec.target_field]
                row_count = int(len(raw_targets))
                if row_count == 0:
                    continue
                axis_mask = (
                    np.asarray(archive["channel_mask"], dtype=np.uint8)
                    if "channel_mask" in archive.files
                    else np.ones((6,), dtype=np.uint8)
                )
                if "subject_id" in archive.files:
                    subject_chunks.append(np.asarray(archive["subject_id"]).astype(str))
                else:
                    all_have_subjects = False

            sid = len(self.shard_files)
            self.shard_files.append(fpath)
            self.axis_masks.append(axis_mask)
            shard_chunks.append(np.full((row_count,), sid, dtype=np.int32))
            row_chunks.append(np.arange(row_count, dtype=np.int32))
            y_dtype = np.float32 if self.task_type == "localization" else np.int64
            label_chunks.append(np.asarray(raw_targets, dtype=y_dtype))

        if not shard_chunks:
            raise ValueError(f"Empty dataset for task '{spec.slug}' across {archive_paths}")

        self.sample_shard_ids = np.concatenate(shard_chunks, axis=0)
        self.sample_row_ids = np.concatenate(row_chunks, axis=0)
        self.labels = np.concatenate(label_chunks, axis=0)
        self.subject_ids: Optional[np.ndarray] = (
            np.concatenate(subject_chunks, axis=0) if (all_have_subjects and subject_chunks) else None
        )

        # Build placement-agnostic instruction prompts
        if self.task_type == "multiclass":
            self.num_classes = len(spec.categories)
            letters = [chr(ord("A") + i) for i in range(self.num_classes)]
            self.options_text = " ".join(f"({c}) {name}." for c, name in zip(letters, spec.categories))
            self.option_to_class_id = {f"({c})": i for i, c in enumerate(letters)}
            self.prompt_text = f"Question: {spec.instruction} Options: {self.options_text} Answer: ("
        elif self.task_type == "binary":
            self.num_classes = 2
            self.options_text = ""
            self.option_to_class_id = {"Yes": 1, "No": 0}
            self.prompt_text = f"Question: {spec.instruction} Answer:"
        else:
            self.num_classes = 0
            self.options_text = ""
            self.option_to_class_id = {}
            self.prompt_text = f"Question: {spec.instruction} Answer:"

        self.prompt_token_ids = [MODALITY_SEP_ID] + self.bpe.encode_ordinary(self.prompt_text)
        self.prompt_tensor = torch.tensor(self.prompt_token_ids, dtype=torch.long)

        self._lru_arrays: OrderedDict[int, np.ndarray] = OrderedDict()
        self._mmap_arrays: Dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.sample_shard_ids)

    def clear_cache(self) -> None:
        self._lru_arrays.clear()

    def subject_balance_profile(self) -> Tuple[int, np.ndarray]:
        """Return `(num_unique_subjects, per_sample_weights)` for SASC-Sampling."""
        count = len(self)
        if self.subject_ids is None or count == 0:
            est_subjects = max(10, int(round(math.sqrt(max(1, count)) / 2.0)))
            return est_subjects, np.ones((count,), dtype=np.float64)
        uniq, inv, freqs = np.unique(self.subject_ids, return_inverse=True, return_counts=True)
        n_subjects = int(len(uniq))
        if 1 < n_subjects < 30:
            weights = 1.0 / np.sqrt(freqs[inv].astype(np.float64))
            weights = weights / max(1e-12, float(weights.mean()))
        else:
            weights = np.ones((count,), dtype=np.float64)
        return n_subjects, weights

    def _load_shard_waveforms(self, sid: int) -> np.ndarray:
        if sid in self._mmap_arrays:
            return self._mmap_arrays[sid]
        npz_path = self.shard_files[sid]
        sidecar = npz_path[:-4] + ".X.npy" if npz_path.endswith(".npz") else npz_path + ".X.npy"
        if os.path.isfile(sidecar):
            arr = np.load(sidecar, mmap_mode="r")
            self._mmap_arrays[sid] = arr
            return arr
        if sid in self._lru_arrays:
            self._lru_arrays.move_to_end(sid)
            return self._lru_arrays[sid]
        with np.load(npz_path, allow_pickle=False) as archive:
            arr = np.asarray(archive["X"], dtype=np.float32)
        self._lru_arrays[sid] = arr
        while len(self._lru_arrays) > self.shard_cache_size:
            self._lru_arrays.popitem(last=False)
        return arr

    def _encode_qa_sequence(self, target_val) -> torch.Tensor:
        if self.task_type == "binary":
            answer_text = f" {self.spec.categories[int(target_val)]}"
            seq_ids = self.prompt_token_ids + self.bpe.encode_ordinary(answer_text) + [EOS_TOKEN_ID]
        elif self.task_type == "multiclass":
            letter = chr(ord("A") + int(target_val))
            full_text = f"Question: {self.spec.instruction} Options: {self.options_text} Answer: ({letter})"
            seq_ids = [MODALITY_SEP_ID] + self.bpe.encode_ordinary(full_text) + [EOS_TOKEN_ID]
        else:
            t_start, t_end = float(target_val[0]), float(target_val[1])
            answer_text = " None" if t_start < 0.0 else f" {t_start:.1f}s to {t_end:.1f}s"
            seq_ids = self.prompt_token_ids + self.bpe.encode_ordinary(answer_text) + [EOS_TOKEN_ID]
        return torch.tensor(seq_ids, dtype=torch.long)

    def __getitem__(self, index: int):
        sid = int(self.sample_shard_ids[index])
        rid = int(self.sample_row_ids[index])
        window = np.asarray(self._load_shard_waveforms(sid)[rid], dtype=np.float32)
        target_val = self.labels[index]

        patches, channel_ids, patch_indices, valid_mask, _, active_count, valid_sensor_len = patchify_inertial_window(
            raw_window=window,
            axis_mask=self.axis_masks[sid],
            patch_samples=self.patch_samples,
            max_tokens=self.max_sensor_tokens,
            channel_mode=self.channel_mode,
            with_causal_mask=True,
        )
        num_steps = valid_sensor_len // max(1, active_count)

        if self.eval_mode:
            text_ids = self.prompt_tensor
            joint_mask = make_joint_causal_mask(
                patches.size(0), text_ids.size(0), num_steps, active_count, valid_sensor_len
            )
            label_tensor = (
                torch.tensor([float(target_val[0]), float(target_val[1])], dtype=torch.float32)
                if self.task_type == "localization"
                else torch.tensor(int(target_val), dtype=torch.long)
            )
            return patches, text_ids, label_tensor, channel_ids, patch_indices, valid_mask, joint_mask

        full_seq = self._encode_qa_sequence(target_val)
        if full_seq.size(0) > self.max_text_tokens:
            full_seq = full_seq[: self.max_text_tokens].clone()
            full_seq[-1] = EOS_TOKEN_ID
        valid_text_len = full_seq.size(0)

        text_ids = torch.full((self.max_text_tokens,), fill_value=EOS_TOKEN_ID, dtype=torch.long)
        text_ids[:valid_text_len] = full_seq

        text_targets = torch.full_like(text_ids, fill_value=-1)
        prompt_len = self.prompt_tensor.size(0)
        if self.task_type == "multiclass":
            prompt_len = max(1, prompt_len - 1)
        if valid_text_len > prompt_len:
            text_targets[prompt_len - 1 : valid_text_len - 1] = text_ids[prompt_len:valid_text_len]

        joint_mask = make_joint_causal_mask(
            patches.size(0), text_ids.size(0), num_steps, active_count, valid_sensor_len
        )
        return patches, text_ids, text_targets, channel_ids, patch_indices, valid_mask, joint_mask


def load_benchmark_datasets(
    benchmark_dir: str | Path,
    splits: Tuple[str, ...] = ("train", "val", "test"),
    requested_tasks: Optional[List[str]] = None,
    patch_samples: int = PATCH_SAMPLES,
    max_sensor_tokens: int = MAX_SENSOR_TOKENS,
    max_text_tokens: int = 160,
    channel_mode: str = "none",
    shard_cache_size: int = 4,
) -> List[Dict[str, Any]]:
    """Directly load pre-split datasets for all 8 LLM4Gait downstream tasks."""
    specs = select_benchmark_tasks(requested_tasks)
    bundles: List[Dict[str, Any]] = []

    for spec in specs:
        bundle: Dict[str, Any] = {
            "task_id": f"{spec.slug}/{spec.target_field}",
            "slug": spec.slug,
            "target_field": spec.target_field,
            "task_type": spec.task_type,
            "spec": spec,
            "eval_metrics": list(spec.eval_metrics),
        }
        for sp in splits:
            archives = locate_split_archives(benchmark_dir, spec, sp)
            ds = GaitInstructionDataset(
                archive_paths=archives,
                spec=spec,
                eval_mode=(sp != "train"),
                patch_samples=patch_samples,
                max_sensor_tokens=max_sensor_tokens,
                max_text_tokens=max_text_tokens,
                channel_mode=channel_mode,
                shard_cache_size=shard_cache_size,
            )
            bundle[f"dataset_{sp}"] = ds
            bundle["num_classes"] = ds.num_classes
            bundle["option_to_class_id"] = ds.option_to_class_id
        bundles.append(bundle)

    return bundles
