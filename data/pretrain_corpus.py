"""
Direct-read pretraining datasets for Stage 1 (Tokenizer) and Stage 2 (Multimodal Pretraining).

Reads pre-split `.npz` files directly from `--train_dir` and `--val_dir`, along with
GPT-2 BPE `uint16` binary text memmaps (`train.bin`). Performs no runtime data splitting.
"""

from __future__ import annotations

from collections import OrderedDict
import glob
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from configs.tasks import MAX_SENSOR_TOKENS, PATCH_SAMPLES
from data.normalization import patchify_inertial_window

_SHARD_SUFFIX_RE = re.compile(r"_part\d+$")


class InertialCorpusDataset(Dataset):
    """Lazy-cached direct-read Dataset over pre-split `.npz` IMU shard files."""

    def __init__(
        self,
        corpus_dir: str | Path,
        patch_samples: int = PATCH_SAMPLES,
        max_tokens: int = MAX_SENSOR_TOKENS,
        channel_mode: str = "none",
        causal_mode: bool = False,
        shard_cache_size: int = 4,
    ):
        super().__init__()
        self.patch_samples = patch_samples
        self.max_tokens = max_tokens
        self.channel_mode = channel_mode
        self.causal_mode = causal_mode
        self.shard_cache_size = max(1, shard_cache_size)

        path_obj = Path(corpus_dir)
        files = sorted(glob.glob(str(path_obj / "*.npz"))) if path_obj.is_dir() else [str(path_obj)]
        if not files:
            raise FileNotFoundError(f"No .npz files found in {corpus_dir}")

        self.shard_files: List[str] = []
        self.corpus_names: List[str] = []
        self.axis_masks: List[np.ndarray] = []

        shard_id_chunks: List[np.ndarray] = []
        local_row_chunks: List[np.ndarray] = []

        for fpath in files:
            stem = os.path.splitext(os.path.basename(fpath))[0]
            corpus_key = _SHARD_SUFFIX_RE.sub("", stem)
            with np.load(fpath, allow_pickle=False) as archive:
                if "X" not in archive.files:
                    continue
                row_count = int(archive["X"].shape[0])
                axis_mask = (
                    np.asarray(archive["channel_mask"], dtype=np.uint8)
                    if "channel_mask" in archive.files
                    else np.ones((6,), dtype=np.uint8)
                )
            if row_count == 0:
                continue

            sid = len(self.shard_files)
            self.shard_files.append(fpath)
            self.corpus_names.append(corpus_key)
            self.axis_masks.append(axis_mask)
            shard_id_chunks.append(np.full((row_count,), sid, dtype=np.int32))
            local_row_chunks.append(np.arange(row_count, dtype=np.int32))

        if shard_id_chunks:
            self.sample_shard_ids = np.concatenate(shard_id_chunks, axis=0)
            self.sample_row_ids = np.concatenate(local_row_chunks, axis=0)
        else:
            self.sample_shard_ids = np.empty((0,), dtype=np.int32)
            self.sample_row_ids = np.empty((0,), dtype=np.int32)

        self._lru_arrays: OrderedDict[int, np.ndarray] = OrderedDict()
        self._mmap_arrays: Dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.sample_shard_ids)

    def clear_cache(self) -> None:
        self._lru_arrays.clear()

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

    def __getitem__(self, index: int):
        sid = int(self.sample_shard_ids[index])
        rid = int(self.sample_row_ids[index])
        window = self._load_shard_waveforms(sid)[rid]
        return patchify_inertial_window(
            raw_window=window,
            axis_mask=self.axis_masks[sid],
            patch_samples=self.patch_samples,
            max_tokens=self.max_tokens,
            channel_mode=self.channel_mode,
            with_causal_mask=self.causal_mode,
        )


class GroupedShardSampler(Sampler[int]):
    """Cache-aware shard-grouped sampler with optional per-corpus epoch cap."""

    def __init__(
        self,
        sample_shard_ids: np.ndarray,
        shuffle: bool = True,
        shards_per_group: int = 4,
        seed: int = 1337,
        rank: int = 0,
        world_size: int = 1,
        corpus_names: Optional[Sequence[str]] = None,
        per_corpus_cap: Optional[int] = None,
    ):
        self.sample_shard_ids = np.asarray(sample_shard_ids)
        self.shuffle = shuffle
        self.shards_per_group = max(1, shards_per_group)
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.corpus_names = list(corpus_names) if corpus_names is not None else None
        self.per_corpus_cap = per_corpus_cap if (per_corpus_cap and per_corpus_cap > 0) else None
        self.epoch = 0

        self._corpus_index_map: Optional[Dict[str, np.ndarray]] = None
        if self.corpus_names is not None and self.per_corpus_cap is not None and len(self.sample_shard_ids) > 0:
            grouped: Dict[str, List[np.ndarray]] = {}
            for sid, cname in enumerate(self.corpus_names):
                rows = np.flatnonzero(self.sample_shard_ids == sid)
                if len(rows) > 0:
                    grouped.setdefault(cname, []).append(rows)
            self._corpus_index_map = {k: np.concatenate(v, axis=0) for k, v in grouped.items()}
            self._epoch_len = sum(min(len(v), self.per_corpus_cap) for v in self._corpus_index_map.values())
        else:
            self._epoch_len = len(self.sample_shard_ids)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        total = len(self.sample_shard_ids)
        if total == 0:
            return iter([])
        rng = np.random.default_rng(self.seed + self.epoch)

        if self._corpus_index_map is not None and self.per_corpus_cap is not None:
            chosen_parts: List[np.ndarray] = []
            for cname in sorted(self._corpus_index_map.keys()):
                rows = self._corpus_index_map[cname]
                if len(rows) > self.per_corpus_cap:
                    rows = rng.choice(rows, size=self.per_corpus_cap, replace=False)
                chosen_parts.append(rows)
            active_rows = np.concatenate(chosen_parts, axis=0)
            active_shards = self.sample_shard_ids[active_rows]
        else:
            active_rows = np.arange(total, dtype=np.int64)
            active_shards = self.sample_shard_ids

        uniq_shards = np.unique(active_shards)
        if self.shuffle:
            rng.shuffle(uniq_shards)

        ordered_chunks: List[np.ndarray] = []
        for offset in range(0, len(uniq_shards), self.shards_per_group):
            group = uniq_shards[offset : offset + self.shards_per_group]
            rows = active_rows[np.isin(active_shards, group)]
            if self.shuffle:
                rng.shuffle(rows)
            ordered_chunks.append(rows)

        merged = np.concatenate(ordered_chunks, axis=0)
        if self.world_size > 1:
            usable = (len(merged) // self.world_size) * self.world_size
            merged = merged[:usable][self.rank :: self.world_size]
        return iter(merged.tolist())

    def __len__(self) -> int:
        return self._epoch_len // self.world_size if self.world_size > 1 else self._epoch_len


class BinaryTextStream:
    """Direct random-window reader over a uint16 GPT-2 BPE `.bin` memmap."""

    def __init__(self, bin_file: str | Path, seq_len: int, batch_size: int, device: str, device_kind: str):
        self.bin_file = str(bin_file)
        self.memmap = np.memmap(self.bin_file, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.device = device
        self.device_kind = device_kind

    def __len__(self) -> int:
        return len(self.memmap)

    def next_batch(self, with_targets: bool = True):
        hi = len(self.memmap) - self.seq_len - (1 if with_targets else 0)
        starts = torch.randint(hi, (self.batch_size,))
        inputs = torch.stack([torch.from_numpy((self.memmap[s : s + self.seq_len]).astype(np.int64)) for s in starts])
        if with_targets:
            targets = torch.stack(
                [torch.from_numpy((self.memmap[s + 1 : s + 1 + self.seq_len]).astype(np.int64)) for s in starts]
            )
            if self.device_kind == "cuda":
                return (
                    inputs.pin_memory().to(self.device, non_blocking=True),
                    targets.pin_memory().to(self.device, non_blocking=True),
                )
            return inputs.to(self.device), targets.to(self.device)
        if self.device_kind == "cuda":
            return inputs.pin_memory().to(self.device, non_blocking=True)
        return inputs.to(self.device)
