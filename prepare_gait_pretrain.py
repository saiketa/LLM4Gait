"""
Unified preprocessing script for the 25 LLM4Gait pre-training datasets:
  1.  compwalk_acl    (COMPWALK-ACL, Zenodo)
  2.  daphnet_fog     (Daphnet Freezing of Gait (FoG), UCI)
  3.  fallalld        (FallAllD, IEEE DataPort)
  4.  earable_imu     (Earable IMU Positioning, Zenodo)
  5.  enabl3s         (ENABL3S, Figshare)
  6.  fau_sensor_pos  (FAU Sensor Position Comparison, Zenodo)
  7.  pd_fog          (Parkinson's Freezing of Gait, Zenodo)
  8.  idol            (IDOL, Zenodo)
  9.  kfall           (KFall, KFall Dataset)
  10. kuopio_gait     (Kuopio Gait Dataset, Zenodo)
  11. meilod          (MEILoD, Mendeley Data)
  12. mobilise_d_tvs  (Mobilise-D TVS, Zenodo)
  13. mpower          (mPower, Synapse)
  14. oxiod           (OxIOD, Oxford DeepIO)
  15. physionet_mg    (PhysioNet Multimodal Gait, PhysioNet)
  16. rnin_vio        (RNIN-VIO, GitHub)
  17. running_drills  (Running Drills IMU, Figshare)
  18. stepwise_gait   (Step-Wise Annotated Multi-Gait IMU, Zenodo)
  19. stroke_rehab    (Stroke Rehabilitation IMU, Zenodo)
  20. tlio            (TLIO, GitHub)
  21. uneven_outdoor  (Uneven Outdoor Gait, Figshare)
  22. walking_trials  (Walking Trials IMU, Figshare)
  23. wmcg            (Wearable Motion Capture for Gait (WMCG), Figshare+)
  24. weargait_pd     (WearGait-PD, Synapse)
  25. whugait         (whuGAIT, GitHub)

Pipeline:
  - Per-channel linear interpolation for missing/invalid samples
  - Resampling to 100 Hz
  - Physical unit standardization (acceleration in m/s^2, angular velocity in rad/s)
  - 6-axis layout [ax, ay, az, gx, gy, gz] with binary channel_mask (zero-padded missing axes)
  - 2.56-second windows (256 samples) with 50% overlap (stride = 128 samples)
  - Strict subject-disjoint train/val split saved as consolidated (auto-sharded) `.npz` archives
    under `<out_dir>/train/` and `<out_dir>/val/`, directly readable by Stage 1 and Stage 2.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import signal

from configs.tasks import GRAVITY_MPS2, SAMPLE_RATE_HZ, WINDOW_SAMPLES

DEFAULT_STRIDE = WINDOW_SAMPLES // 2  # 128 samples (50% overlap)
DEG_TO_RAD = math.pi / 180.0
DEFAULT_SHARD_WINDOWS = 200_000


# ---------------------------------------------------------------------------
# Signal harmonization helpers
# ---------------------------------------------------------------------------
def repair_missing_values(arr: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN/Inf values per channel on a (T, C) array."""
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.ndim == 1:
        out = out[:, None]
    grid = np.arange(out.shape[0])
    for ch in range(out.shape[1]):
        col = out[:, ch]
        invalid = ~np.isfinite(col)
        if invalid.all():
            col[:] = 0.0
        elif invalid.any():
            col[invalid] = np.interp(grid[invalid], grid[~invalid], col[~invalid])
    return out


def resample_uniform(
    data: np.ndarray,
    source_hz: float,
    target_hz: float = float(SAMPLE_RATE_HZ),
) -> np.ndarray:
    """Polyphase resampling from a fixed sampling rate to 100 Hz."""
    clean = repair_missing_values(data)
    if clean.shape[0] < 4 or abs(source_hz - target_hz) < 1e-3:
        return clean.astype(np.float32)
    up = int(round(target_hz * 10))
    down = int(round(source_hz * 10))
    gcd_val = math.gcd(up, down)
    return signal.resample_poly(clean, up // gcd_val, down // gcd_val, axis=0).astype(np.float32)


def resample_irregular(
    timestamps_sec: np.ndarray,
    data: np.ndarray,
    target_hz: float = float(SAMPLE_RATE_HZ),
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate irregularly timestamped (T, C) records onto a uniform 100 Hz grid."""
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    clean = repair_missing_values(data)
    order = np.argsort(ts, kind="mergesort")
    ts, clean = ts[order], clean[order]
    keep = np.concatenate(([True], np.diff(ts) > 1e-6))
    ts, clean = ts[keep], clean[keep]
    if len(ts) < 4 or (ts[-1] - ts[0]) < (WINDOW_SAMPLES / target_hz):
        return np.empty((0,), dtype=np.float64), np.empty((0, clean.shape[1]), dtype=np.float32)
    n_out = int(math.floor((ts[-1] - ts[0]) * target_hz)) + 1
    t_grid = ts[0] + np.arange(n_out, dtype=np.float64) / target_hz
    out = np.empty((n_out, clean.shape[1]), dtype=np.float32)
    for ch in range(clean.shape[1]):
        out[:, ch] = np.interp(t_grid, ts, clean[:, ch])
    return t_grid, out


def standardize_six_axis(
    accel: np.ndarray,
    gyro: Optional[np.ndarray] = None,
    accel_in_g: bool = False,
    gyro_in_deg: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble (T, 6) [ax, ay, az, gx, gy, gz] in (m/s^2, rad/s) and binary channel_mask."""
    acc = np.asarray(accel, dtype=np.float32)
    if acc.ndim == 1:
        acc = acc[:, None]
    if accel_in_g:
        acc = acc * np.float32(GRAVITY_MPS2)
    n_steps = acc.shape[0]
    out = np.zeros((n_steps, 6), dtype=np.float32)
    mask = np.zeros((6,), dtype=np.uint8)
    n_acc = min(3, acc.shape[1])
    out[:, :n_acc] = acc[:, :n_acc]
    mask[:n_acc] = 1
    if gyro is not None:
        gyr = np.asarray(gyro, dtype=np.float32)
        if gyr.ndim == 1:
            gyr = gyr[:, None]
        if gyro_in_deg:
            gyr = gyr * np.float32(DEG_TO_RAD)
        length = min(n_steps, gyr.shape[0])
        n_gyr = min(3, gyr.shape[1])
        out[:length, 3 : 3 + n_gyr] = gyr[:length, :n_gyr]
        mask[3 : 3 + n_gyr] = 1
    return out, mask


def slice_sliding_windows(
    seq: np.ndarray,
    win_len: int = WINDOW_SAMPLES,
    stride: int = DEFAULT_STRIDE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice a (T, C) array into sliding windows of shape (N, win_len, C)."""
    total = seq.shape[0]
    if total < win_len:
        return (
            np.empty((0, win_len, seq.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )
    starts = np.arange(0, total - win_len + 1, stride, dtype=np.int64)
    ends = starts + win_len
    windows = np.stack([seq[s:e] for s, e in zip(starts, ends)], axis=0).astype(np.float32, copy=False)
    return windows, starts, ends


def find_column(columns: Sequence[Any], patterns: Sequence[str]) -> Optional[Any]:
    lower_map = {str(c).strip().lower(): c for c in columns}
    for pat in patterns:
        for lc, orig in lower_map.items():
            if re.search(pat, lc):
                return orig
    return None


def extract_six_axis_from_df(
    df: pd.DataFrame,
    prefix: str = "",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Heuristic extractor for (acc_xyz, gyro_xyz) from tabular IMU DataFrames."""
    cols = [c for c in df.columns if (not prefix or prefix.lower() in str(c).lower())]
    ax = find_column(cols, [r"acc[_\s\-\.]*x", r"accel.*x", r"(^|_)ax$", r"freeacc_x", r"user_acc_x", r"linear_acc.*x"])
    ay = find_column(cols, [r"acc[_\s\-\.]*y", r"accel.*y", r"(^|_)ay$", r"freeacc_y", r"user_acc_y", r"linear_acc.*y"])
    az = find_column(cols, [r"acc[_\s\-\.]*z", r"accel.*z", r"(^|_)az$", r"freeacc_z", r"user_acc_z", r"linear_acc.*z"])
    if not (ax and ay and az):
        return None, None
    acc = df[[ax, ay, az]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)

    gx = find_column(cols, [r"gyr[o]?[_\s\-\.]*x", r"gyro.*x", r"(^|_)gx$", r"angvel.*x", r"rot.*x"])
    gy = find_column(cols, [r"gyr[o]?[_\s\-\.]*y", r"gyro.*y", r"(^|_)gy$", r"angvel.*y", r"rot.*y"])
    gz = find_column(cols, [r"gyr[o]?[_\s\-\.]*z", r"gyro.*z", r"(^|_)gz$", r"angvel.*z", r"rot.*z"])
    gyro = None
    if gx and gy and gz:
        gyro = df[[gx, gy, gz]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    return acc, gyro


class SubjectSplitShardWriter:
    """
    Deterministically assigns each subject to `train` or `val` (subject-disjoint) and writes
    consolidated (auto-sharded) `.npz` archives into `<out_dir>/train/` and `<out_dir>/val/`.
    """

    def __init__(
        self,
        out_dir: str,
        dataset_slug: str,
        channel_mask: np.ndarray,
        val_ratio: float = 0.1,
        seed: int = 42,
        max_windows_per_shard: int = DEFAULT_SHARD_WINDOWS,
    ):
        self.out_dir = out_dir
        self.dataset_slug = dataset_slug
        self.channel_mask = np.asarray(channel_mask, dtype=np.uint8)
        self.val_ratio = float(val_ratio)
        self.seed = int(seed)
        self.max_windows = int(max_windows_per_shard)
        self._subject_split: Dict[str, str] = {}
        self._buffers: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {"train": [], "val": []}
        self._counts: Dict[str, int] = {"train": 0, "val": 0}
        self._shard_idx: Dict[str, int] = {"train": 0, "val": 0}
        self._totals: Dict[str, int] = {"train": 0, "val": 0}
        for split in ("train", "val"):
            os.makedirs(os.path.join(self.out_dir, split), exist_ok=True)

    def _route_subject(self, subject_id: str) -> str:
        if subject_id not in self._subject_split:
            digest = hashlib.sha256(f"{self.seed}:{self.dataset_slug}:{subject_id}".encode("utf-8")).digest()
            u = int.from_bytes(digest[:8], "big") / float(1 << 64)
            self._subject_split[subject_id] = "val" if u < self.val_ratio else "train"
        return self._subject_split[subject_id]

    def add(self, windows: np.ndarray, subject_ids: Sequence[str] | np.ndarray) -> None:
        if len(windows) == 0:
            return
        win_arr = np.asarray(windows, dtype=np.float32)
        subj_arr = np.asarray(subject_ids, dtype="U40")
        if len(subj_arr) != len(win_arr):
            raise ValueError(f"Mismatched window ({len(win_arr)}) and subject_id ({len(subj_arr)}) lengths.")

        # Fast path when all rows share the same subject_id
        first = str(subj_arr[0])
        if np.all(subj_arr == first):
            split = self._route_subject(first)
            self._append(split, win_arr, subj_arr)
            return

        routes = np.array([self._route_subject(str(s)) for s in subj_arr])
        for split in ("train", "val"):
            sel = routes == split
            if sel.any():
                self._append(split, win_arr[sel], subj_arr[sel])

    def _append(self, split: str, win_arr: np.ndarray, subj_arr: np.ndarray) -> None:
        self._buffers[split].append((win_arr, subj_arr))
        self._counts[split] += len(win_arr)
        self._totals[split] += len(win_arr)
        if self._counts[split] >= self.max_windows:
            self._flush(split, sharded=True)

    def _flush(self, split: str, sharded: bool) -> None:
        if not self._buffers[split]:
            return
        x_cat = np.concatenate([w for w, _ in self._buffers[split]], axis=0).astype(np.float32, copy=False)
        s_cat = np.concatenate([s for _, s in self._buffers[split]], axis=0)
        suffix = f"_part{self._shard_idx[split]:03d}" if sharded else ""
        out_path = os.path.join(self.out_dir, split, f"{self.dataset_slug}{suffix}.npz")
        np.savez(out_path, X=x_cat, channel_mask=self.channel_mask, subject_id=s_cat)
        self._buffers[split].clear()
        self._counts[split] = 0
        self._shard_idx[split] += 1

    def finalize(self) -> Dict[str, int]:
        for split in ("train", "val"):
            self._flush(split, sharded=(self._shard_idx[split] > 0))
        print(
            f"  [DONE {self.dataset_slug}] train={self._totals['train']:,}, "
            f"val={self._totals['val']:,} windows ({len(self._subject_split)} subjects)",
            flush=True,
        )
        return dict(self._totals)


# ---------------------------------------------------------------------------
# 1. COMPWALK-ACL (Zenodo 15624356, 60 Hz Xsens MVN .xlsx)
# ---------------------------------------------------------------------------
def prepare_compwalk_acl(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    ds_dir = os.path.join(raw_dir, "COMPWALK-ACL")
    writer = SubjectSplitShardWriter(out_dir, "compwalk_acl", np.ones(6, dtype=np.uint8), val_ratio, seed)

    def _read_xlsx_segments(fp: str, sheet_name: str) -> Dict[str, np.ndarray]:
        try:
            df = pd.read_excel(fp, sheet_name=sheet_name)
        except Exception:
            return {}
        if len(df) < 128:
            return {}
        cols = [str(c).strip() for c in df.columns]
        col_set = set(cols)
        df.columns = cols
        out: Dict[str, np.ndarray] = {}
        for col in cols:
            if col.endswith(" x"):
                seg = col[:-2]
                if f"{seg} y" in col_set and f"{seg} z" in col_set:
                    arr = df[[f"{seg} x", f"{seg} y", f"{seg} z"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
                    if np.isfinite(arr).all(axis=1).sum() >= 128:
                        out[seg] = arr
        return out

    for grp in ("Healthy adults", "Healthy adolescents", "ACLD", "ACLR"):
        g_dir = os.path.join(ds_dir, grp)
        if not os.path.isdir(g_dir):
            continue
        for fp in sorted(glob.glob(os.path.join(g_dir, "**", "*.xlsx"), recursive=True)):
            rel = os.path.relpath(fp, g_dir).split(os.sep)
            subj = f"{grp}_{rel[0]}"
            acc_map = _read_xlsx_segments(fp, "Segment Acceleration") or _read_xlsx_segments(fp, "Sensor Free Acceleration")
            gyr_map = _read_xlsx_segments(fp, "Segment Angular Velocity")
            for seg, acc in acc_map.items():
                gyr = gyr_map.get(seg)
                if gyr is not None:
                    length = min(len(acc), len(gyr))
                    acc, gyr = acc[:length], gyr[:length]
                acc_100 = resample_uniform(acc, 60.0)
                gyr_100 = resample_uniform(gyr, 60.0) if gyr is not None else None
                x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=False, gyro_in_deg=False)
                wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 2. Daphnet Freezing of Gait (FoG) (UCI 245, 64 Hz 3-axis accel in mg)
# ---------------------------------------------------------------------------
def prepare_daphnet_fog(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    zp = os.path.join(raw_dir, "Daphnet-FoG", "daphnet_freezing_of_gait.zip")
    writer = SubjectSplitShardWriter(out_dir, "daphnet_fog", np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8), val_ratio, seed)
    placements = (slice(1, 4), slice(4, 7), slice(7, 10))

    def _consume_txt(raw_bytes: bytes, subj: str) -> None:
        arr = np.loadtxt(io.BytesIO(raw_bytes), dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 11:
            return
        ann = arr[:, 10].astype(np.int64)
        valid = (ann == 1) | (ann == 2)
        if valid.sum() < 164:
            return
        arr = arr[valid]
        for slc in placements:
            acc_g = arr[:, slc] / 1000.0
            acc_100 = resample_uniform(acc_g, 64.0)
            x6, _ = standardize_six_axis(acc_100, None, accel_in_g=True)
            wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
            if len(wins):
                writer.add(wins, np.full(len(wins), subj, dtype="U40"))

    if os.path.isfile(zp):
        with zipfile.ZipFile(zp, "r") as outer_zf:
            for nm in sorted(outer_zf.namelist()):
                if nm.lower().endswith(".zip"):
                    with zipfile.ZipFile(io.BytesIO(outer_zf.read(nm)), "r") as inner_zf:
                        for inm in sorted(inner_zf.namelist()):
                            m = re.search(r"(S\d+)R\d+\.txt$", inm, re.I)
                            if m:
                                _consume_txt(inner_zf.read(inm), m.group(1).upper())
                else:
                    m = re.search(r"(S\d+)R\d+\.txt$", nm, re.I)
                    if m:
                        _consume_txt(outer_zf.read(nm), m.group(1).upper())
    writer.finalize()


# ---------------------------------------------------------------------------
# 3. FallAllD (IEEE DataPort, 238 Hz / 40 Hz 6-axis IMU)
# ---------------------------------------------------------------------------
def prepare_fallalld(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    ds_dir = os.path.join(raw_dir, "FallAllD")
    zp = next(iter(sorted(glob.glob(os.path.join(ds_dir, "*.zip")))), "")
    writer = SubjectSplitShardWriter(out_dir, "fallalld", np.ones(6, dtype=np.uint8), val_ratio, seed)
    acc_sens_g = 0.000244
    gyr_sens_dps = 0.07

    if os.path.isfile(zp):
        with zipfile.ZipFile(zp, "r") as zf:
            pkl_name = next(
                (n for n in zf.namelist() if n.endswith("FallAllD.pkl")),
                next((n for n in zf.namelist() if n.endswith(".pkl")), None),
            )
            if pkl_name is not None:
                orig_fs = 40.0 if "40SamplesPerSec" in pkl_name else 238.0
                df = pd.read_pickle(io.BytesIO(zf.read(pkl_name)))
                for _, row in df.iterrows():
                    try:
                        acc = np.asarray(row["Acc"], dtype=np.float32)
                        gyr = np.asarray(row["Gyr"], dtype=np.float32) if "Gyr" in row and row["Gyr"] is not None else None
                    except Exception:
                        continue
                    if acc.ndim != 2 or acc.shape[1] < 3 or len(acc) < int(orig_fs * 2.56):
                        continue
                    acc = acc[:, :3]
                    gyr = gyr[: len(acc), :3] if (gyr is not None and gyr.ndim == 2 and gyr.shape[1] >= 3) else None
                    med_norm = float(np.median(np.linalg.norm(acc, axis=1)))
                    if med_norm > 100.0:
                        acc = acc * acc_sens_g
                        acc_in_g = True
                        if gyr is not None:
                            gyr = gyr * gyr_sens_dps
                    else:
                        acc_in_g = med_norm < 3.0
                    acc_100 = resample_uniform(acc, orig_fs)
                    gyr_100 = resample_uniform(gyr, orig_fs) if gyr is not None else None
                    x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=acc_in_g, gyro_in_deg=True)
                    wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                    if len(wins):
                        subj = f"S{int(row['SubjectID']):02d}"
                        writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 4. Earable IMU Positioning (Zenodo 20594004)
# ---------------------------------------------------------------------------
def prepare_earable_imu(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    ds_dir = os.path.join(raw_dir, "Earable-IMU-Positioning")
    writer = SubjectSplitShardWriter(out_dir, "earable_imu_positioning", np.ones(6, dtype=np.uint8), val_ratio, seed)

    for fp in sorted(glob.glob(os.path.join(ds_dir, "**", "*.csv"), recursive=True)):
        try:
            df = pd.read_csv(fp)
        except Exception:
            continue
        acc, gyr = extract_six_axis_from_df(df)
        if acc is None or len(acc) < 128:
            continue
        t_col = find_column(df.columns, [r"^time", r"timestamp", r"^t$"])
        if t_col is not None:
            t_sec = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=np.float64)
            if np.nanmax(t_sec) > 1e6:
                t_sec = (t_sec - t_sec[0]) / 1000.0
            _, acc_100 = resample_irregular(t_sec, acc)
            _, gyr_100 = resample_irregular(t_sec, gyr) if gyr is not None else (None, None)
        else:
            acc_100 = resample_uniform(acc, 100.0)
            gyr_100 = resample_uniform(gyr, 100.0) if gyr is not None else None
        if len(acc_100) < WINDOW_SAMPLES:
            continue
        med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
        x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
        wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
        if len(wins):
            m_sub = re.search(r"(sub[_-]?\d+|p\d+|s\d+)", fp, re.I)
            subj = m_sub.group(1) if m_sub else os.path.splitext(os.path.basename(fp))[0]
            writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 5. ENABL3S (Figshare 5362627, 500 Hz -> 100 Hz)
# ---------------------------------------------------------------------------
def prepare_enabl3s(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    ds_dir = os.path.join(raw_dir, "ENABL3S")
    writer = SubjectSplitShardWriter(out_dir, "enabl3s", np.ones(6, dtype=np.uint8), val_ratio, seed)

    def _consume_df(df: pd.DataFrame, subj: str) -> None:
        for seg in ("Right_Shank", "Left_Shank", "Right_Thigh", "Left_Thigh", "Waist"):
            acc, gyr = extract_six_axis_from_df(df, prefix=seg)
            if acc is None or len(acc) < 512:
                continue
            acc_100 = resample_uniform(acc, 500.0)
            gyr_100 = resample_uniform(gyr, 500.0) if gyr is not None else None
            med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
            x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
            wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
            if len(wins):
                writer.add(wins, np.full(len(wins), subj, dtype="U40"))

    seen = set()
    for folder in sorted(glob.glob(os.path.join(ds_dir, "AB*"))):
        if os.path.isdir(folder):
            subj = os.path.basename(folder)
            seen.add(subj)
            for fp in sorted(glob.glob(os.path.join(folder, "Processed", "*_post.csv"))):
                try:
                    _consume_df(pd.read_csv(fp), subj)
                except Exception:
                    continue
    for zp in sorted(glob.glob(os.path.join(ds_dir, "AB*.zip"))):
        subj = os.path.splitext(os.path.basename(zp))[0]
        if subj in seen:
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in sorted(zf.namelist()):
                if "/processed/" in nm.lower() and nm.lower().endswith("_post.csv") and not nm.startswith("__MACOSX"):
                    try:
                        _consume_df(pd.read_csv(io.BytesIO(zf.read(nm))), subj)
                    except Exception:
                        continue
    writer.finalize()


# ---------------------------------------------------------------------------
# 6. FAU Sensor Position Comparison (Zenodo 5747173, NilsPodX 204.8 Hz)
# ---------------------------------------------------------------------------
def prepare_fau_sensor_pos(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    from nilspodlib import Dataset as NilsPodDataset

    ds_dir = os.path.join(raw_dir, "FAU-SensorPositionComparison")
    writer = SubjectSplitShardWriter(out_dir, "fau_sensor_position", np.ones(6, dtype=np.uint8), val_ratio, seed)

    for fp in sorted(glob.glob(os.path.join(ds_dir, "**", "*.bin"), recursive=True)):
        try:
            nds = NilsPodDataset.from_bin_file(fp, legacy_support="resolve")
            acc = np.asarray(nds.acc.data, dtype=np.float32)
            gyr = np.asarray(nds.gyro.data, dtype=np.float32) if getattr(nds, "gyro", None) is not None else None
            orig_fs = float(getattr(nds.info, "sampling_rate_hz", 204.8))
        except Exception:
            continue
        if acc.ndim != 2 or acc.shape[1] < 3 or len(acc) < int(orig_fs * 2.56):
            continue
        acc_100 = resample_uniform(acc[:, :3], orig_fs)
        gyr_100 = resample_uniform(gyr[:, :3], orig_fs) if (gyr is not None and gyr.ndim == 2 and gyr.shape[1] >= 3) else None
        med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
        x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
        wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
        if len(wins):
            parts = os.path.normpath(fp).split(os.sep)
            subj = parts[-3] if len(parts) >= 3 and parts[-2].lower() == "imu" else os.path.splitext(parts[-1])[0]
            writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 7. Parkinson's Freezing of Gait (Zenodo 10959560, 3-axis lower-back accel)
# ---------------------------------------------------------------------------
def prepare_pd_fog(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    ds_dir = os.path.join(raw_dir, "freezing-of-gait-zenodo-10959560")
    writer = SubjectSplitShardWriter(out_dir, "freezing_of_gait", np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8), val_ratio, seed)

    for fp in sorted(glob.glob(os.path.join(ds_dir, "**", "*.csv"), recursive=True)):
        bn = os.path.basename(fp).lower()
        if any(k in bn for k in ("metadata", "events", "solution", "subjects", "tasks")):
            continue
        try:
            df = pd.read_csv(fp)
        except Exception:
            continue
        if not {"AccV", "AccML", "AccAP"}.issubset(df.columns):
            continue
        is_tdcs = "tdcs" in fp.lower()
        orig_fs = 128.0 if is_tdcs else 100.0
        acc = df[["AccV", "AccML", "AccAP"]].to_numpy(dtype=np.float32)
        acc_100 = resample_uniform(acc, orig_fs)
        x6, _ = standardize_six_axis(acc_100, None, accel_in_g=(not is_tdcs))
        wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
        if len(wins):
            subj = os.path.splitext(os.path.basename(fp))[0]
            writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 8. IDOL (Zenodo 4484093, 100 Hz smartphone feather files)
# ---------------------------------------------------------------------------
def prepare_idol(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    ds_dir = os.path.join(raw_dir, "IDOL-Zenodo-4484093")
    writer = SubjectSplitShardWriter(out_dir, "idol", np.ones(6, dtype=np.uint8), val_ratio, seed)
    req_cols = ["iphoneAccX", "iphoneAccY", "iphoneAccZ", "iphoneGyroX", "iphoneGyroY", "iphoneGyroZ"]

    for zp in sorted(glob.glob(os.path.join(ds_dir, "building*.zip"))):
        bldg = os.path.splitext(os.path.basename(zp))[0]
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in sorted(zf.namelist()):
                if not nm.lower().endswith(".feather") or nm.startswith("__MACOSX"):
                    continue
                try:
                    df = pd.read_feather(io.BytesIO(zf.read(nm)))
                except Exception:
                    continue
                if not all(c in df.columns for c in req_cols) or len(df) < WINDOW_SAMPLES:
                    continue
                acc = df[["iphoneAccX", "iphoneAccY", "iphoneAccZ"]].to_numpy(dtype=np.float32)
                gyr = df[["iphoneGyroX", "iphoneGyroY", "iphoneGyroZ"]].to_numpy(dtype=np.float32)
                if "timestamp" in df.columns:
                    ts = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(dtype=np.float64)
                    dt_med = float(np.nanmedian(np.diff(ts))) if len(ts) > 2 else 0.01
                    if dt_med > 1e5:
                        ts = (ts - ts[0]) / 1e9
                    elif dt_med > 1.0:
                        ts = (ts - ts[0]) / 1e3
                    else:
                        ts = ts - ts[0]
                    _, acc_100 = resample_irregular(ts, acc)
                    _, gyr_100 = resample_irregular(ts, gyr)
                else:
                    acc_100 = resample_uniform(acc, 100.0)
                    gyr_100 = resample_uniform(gyr, 100.0)
                if len(acc_100) < WINDOW_SAMPLES:
                    continue
                med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=False)
                wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    seq = f"{bldg}_{os.path.basename(os.path.dirname(nm))}_{os.path.splitext(os.path.basename(nm))[0]}"
                    writer.add(wins, np.full(len(wins), seq, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 9. KFall (100 Hz lower-back 6-axis IMU)
# ---------------------------------------------------------------------------
def prepare_kfall(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    zp = os.path.join(raw_dir, "KFall", "kfall-dataset.zip")
    writer = SubjectSplitShardWriter(out_dir, "kfall", np.ones(6, dtype=np.uint8), val_ratio, seed)

    if os.path.isfile(zp):
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in sorted(zf.namelist()):
                if not nm.lower().endswith(".csv") or nm.startswith("__MACOSX"):
                    continue
                m = re.search(r"S(?:A)?(\d+).*?T(\d+)", os.path.basename(nm), re.I)
                if not m:
                    continue
                subj = f"SA{int(m.group(1)):02d}"
                try:
                    df = pd.read_csv(io.BytesIO(zf.read(nm)))
                except Exception:
                    continue
                acc, gyr = extract_six_axis_from_df(df)
                if acc is None or len(acc) < WINDOW_SAMPLES:
                    continue
                acc_100 = resample_uniform(acc, 100.0)
                gyr_100 = resample_uniform(gyr, 100.0) if gyr is not None else None
                med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
                wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 10. Kuopio Gait Dataset (Zenodo 10559504, 100 Hz 3-axis accel)
# ---------------------------------------------------------------------------
def prepare_kuopio_gait(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    import scipy.io as sio

    ds_dir = os.path.join(raw_dir, "Kuopio-Gait-Zenodo-10559504")
    writer = SubjectSplitShardWriter(out_dir, "kuopio_gait", np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8), val_ratio, seed)

    def _consume_mat(source: Any, subj: str) -> None:
        try:
            mat = sio.loadmat(source, squeeze_me=True, struct_as_record=False)
        except Exception:
            return
        sensors = mat.get("sensors")
        if sensors is None or not hasattr(sensors, "_fieldnames"):
            return
        for sname in sensors._fieldnames:
            sobj = getattr(sensors, sname, None)
            if sobj is None:
                continue
            acc = getattr(sobj, "calibratedAcceleration", None)
            if acc is None:
                acc = getattr(sobj, "rawAcceleration", None)
            if acc is None:
                continue
            acc = np.asarray(acc, dtype=np.float32)
            if acc.ndim != 2 or acc.shape[1] < 3 or len(acc) < WINDOW_SAMPLES:
                continue
            acc_100 = resample_uniform(acc[:, :3], 100.0)
            med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
            x6, _ = standardize_six_axis(acc_100, None, accel_in_g=(med_norm < 3.0))
            wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
            if len(wins):
                writer.add(wins, np.full(len(wins), subj, dtype="U40"))

    seen = set()
    for idx in range(1, 52):
        subj = f"{idx:02d}"
        s_dir = os.path.join(ds_dir, subj, "imu_extracted")
        if os.path.isdir(s_dir):
            seen.add(subj)
            for fp in sorted(glob.glob(os.path.join(s_dir, "*.mat"))):
                _consume_mat(fp, subj)
    for zname in ("measurement_data_1_to_17.zip", "measurement_data_18_to_34.zip"):
        zp = os.path.join(ds_dir, zname)
        if not os.path.isfile(zp):
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in sorted(zf.namelist()):
                if "/imu_extracted/" not in nm.lower() or not nm.lower().endswith(".mat"):
                    continue
                subj = nm.split("/")[0]
                if subj not in seen:
                    _consume_mat(io.BytesIO(zf.read(nm)), subj)
    writer.finalize()


# ---------------------------------------------------------------------------
# 11. MEILoD (Mendeley Data ydz48cby4t, 148.15 Hz Trigno IMU)
# ---------------------------------------------------------------------------
def prepare_meilod(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    ds_dir = os.path.join(raw_dir, "MEILoD")
    zp = next(iter(sorted(glob.glob(os.path.join(ds_dir, "*.zip")))), "")
    writer = SubjectSplitShardWriter(out_dir, "meilod", np.ones(6, dtype=np.uint8), val_ratio, seed)

    def _consume_csv(fp: str) -> None:
        subj = os.path.splitext(os.path.basename(fp))[0]
        try:
            df = pd.read_csv(fp, low_memory=False)
        except Exception:
            return
        df.columns = [str(c).strip() for c in df.columns]
        if all(c in df.columns for c in ("ACC X (G)", "ACC Y (G)", "ACC Z (G)")):
            acc = df[["ACC X (G)", "ACC Y (G)", "ACC Z (G)"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
            gyr = (
                df[["GYRO X (deg/s)", "GYRO Y (deg/s)", "GYRO Z (deg/s)"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
                if all(c in df.columns for c in ("GYRO X (deg/s)", "GYRO Y (deg/s)", "GYRO Z (deg/s)"))
                else None
            )
        else:
            acc, gyr = extract_six_axis_from_df(df)
        if acc is None or len(acc) < 256:
            return
        acc_100 = resample_uniform(acc, 148.15)
        gyr_100 = resample_uniform(gyr, 148.15) if gyr is not None else None
        med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
        x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
        wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
        if len(wins):
            writer.add(wins, np.full(len(wins), subj, dtype="U40"))

    existing_csvs = sorted(glob.glob(os.path.join(ds_dir, "**", "Participant_*.csv"), recursive=True))
    if existing_csvs:
        for fp in existing_csvs:
            _consume_csv(fp)
    elif os.path.isfile(zp):
        tmp_dir = tempfile.mkdtemp(prefix="llm4gait_meilod_")
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                rar_nm = next((n for n in zf.namelist() if "raw dataset.rar" in n.lower()), None)
                if rar_nm is not None:
                    zf.extract(rar_nm, tmp_dir)
                    subprocess.run(["unrar", "x", "-o+", "-idq", os.path.join(tmp_dir, rar_nm), tmp_dir + "/"], check=False)
            for fp in sorted(glob.glob(os.path.join(tmp_dir, "**", "Participant_*.csv"), recursive=True)):
                _consume_csv(fp)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    writer.finalize()


# ---------------------------------------------------------------------------
# 12. Mobilise-D TVS (Zenodo 13899386, 100 Hz MATLAB v7 / v7.3 HDF5)
# ---------------------------------------------------------------------------
def prepare_mobilise_d_tvs(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    import h5py
    import scipy.io as sio

    ds_dir = os.path.join(raw_dir, "Mobilise-D-TVS")
    writer = SubjectSplitShardWriter(out_dir, "mobilise_d_tvs", np.ones(6, dtype=np.uint8), val_ratio, seed)

    for cohort in ("HA", "PD", "MS", "PFF", "COPD", "CHF"):
        c_dir = os.path.join(ds_dir, cohort)
        if not os.path.isdir(c_dir):
            continue
        for mat_path in sorted(glob.glob(os.path.join(c_dir, "**", "data.mat"), recursive=True)):
            rel = os.path.relpath(mat_path, c_dir).split(os.sep)
            subj = f"{cohort}_{rel[0]}"
            trials: List[Tuple[float, np.ndarray, Optional[np.ndarray]]] = []
            try:
                with h5py.File(mat_path, "r") as hf:
                    if "data" in hf:
                        for tk in hf["data"].keys():
                            tg = hf["data"][tk]
                            if not isinstance(tg, h5py.Group):
                                continue
                            for test_k in tg.keys():
                                test_g = tg[test_k]
                                if not isinstance(test_g, h5py.Group):
                                    continue
                                for tr_k in test_g.keys():
                                    tr = test_g[tr_k]
                                    if not isinstance(tr, h5py.Group):
                                        continue
                                    seen_pl = set()
                                    for grp_name in ("SU", "SU_INDIP"):
                                        if grp_name not in tr or not isinstance(tr[grp_name], h5py.Group):
                                            continue
                                        for s_key in tr[grp_name].keys():
                                            pl = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(s_key)).lower()
                                            if pl in ("lb", "lowerback"):
                                                pl = "lower_back"
                                            if pl in seen_pl:
                                                continue
                                            s_grp = tr[grp_name][s_key]
                                            if not isinstance(s_grp, h5py.Group) or "Acc" not in s_grp:
                                                continue
                                            acc = np.array(s_grp["Acc"]).T
                                            gyr = np.array(s_grp["Gyr"]).T if "Gyr" in s_grp else None
                                            fs = float(np.array(s_grp["Fs"]).squeeze()) if "Fs" in s_grp else 100.0
                                            seen_pl.add(pl)
                                            trials.append((fs, acc, gyr))
            except OSError:
                try:
                    mat = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
                    d_obj = mat.get("data")
                    if d_obj is not None and hasattr(d_obj, "_fieldnames"):
                        for tk in d_obj._fieldnames:
                            tg = getattr(d_obj, tk, None)
                            if not hasattr(tg, "_fieldnames"):
                                continue
                            for test_k in tg._fieldnames:
                                test_g = getattr(tg, test_k, None)
                                if not hasattr(test_g, "_fieldnames"):
                                    continue
                                for tr_k in test_g._fieldnames:
                                    tr = getattr(test_g, tr_k, None)
                                    if not hasattr(tr, "_fieldnames"):
                                        continue
                                    seen_pl = set()
                                    for grp_name in ("SU", "SU_INDIP"):
                                        su = getattr(tr, grp_name, None)
                                        if su is None or not hasattr(su, "_fieldnames"):
                                            continue
                                        for s_key in su._fieldnames:
                                            pl = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(s_key)).lower()
                                            if pl in ("lb", "lowerback"):
                                                pl = "lower_back"
                                            if pl in seen_pl:
                                                continue
                                            s_obj = getattr(su, s_key, None)
                                            acc = getattr(s_obj, "Acc", None)
                                            if acc is None:
                                                continue
                                            acc = np.asarray(acc, dtype=np.float32)
                                            gyr = getattr(s_obj, "Gyr", None)
                                            gyr = np.asarray(gyr, dtype=np.float32) if gyr is not None else None
                                            fs_obj = getattr(s_obj, "Fs", 100.0)
                                            if hasattr(fs_obj, "Acc"):
                                                fs = float(np.asarray(fs_obj.Acc).squeeze())
                                            elif np.isscalar(fs_obj):
                                                fs = float(fs_obj)
                                            else:
                                                fs = 100.0
                                            seen_pl.add(pl)
                                            trials.append((fs, acc, gyr))
                except Exception:
                    continue

            for fs, acc, gyr in trials:
                if acc.ndim != 2 or acc.shape[1] < 3 or acc.shape[0] < int(fs * 2.56):
                    continue
                acc_100 = resample_uniform(acc[:, :3], fs)
                gyr_100 = resample_uniform(gyr[:, :3], fs) if (gyr is not None and gyr.ndim == 2 and gyr.shape[1] >= 3) else None
                med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
                wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 13. mPower (Synapse syn4993293, CoreMotion smartphone walking tars)
# ---------------------------------------------------------------------------
def prepare_mpower(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    ds_dir = os.path.join(raw_dir, "mPower")
    walk_csv = os.path.join(ds_dir, "Walking_Activity.csv")
    shards_dir = os.path.join(ds_dir, "walking_shards")
    writer = SubjectSplitShardWriter(out_dir, "mpower", np.ones(6, dtype=np.uint8), val_ratio, seed)

    fh_to_hc: Dict[str, str] = {}
    if os.path.isfile(walk_csv):
        df_walk = pd.read_csv(walk_csv, low_memory=False)
        fh_cols = [c for c in df_walk.columns if c.endswith(".json.items") and ("accel_" in c or "deviceMotion_" in c)]
        if "healthCode" in df_walk.columns:
            for _, r in df_walk[["healthCode"] + fh_cols].iterrows():
                hc = str(r["healthCode"]).strip()
                if not hc or hc.lower() == "nan":
                    continue
                for col in fh_cols:
                    val = r[col]
                    if pd.notna(val):
                        try:
                            fh_to_hc[str(int(float(val)))] = hc
                        except (TypeError, ValueError):
                            fh_to_hc[str(val).strip()] = hc

    for tar_path in sorted(glob.glob(os.path.join(shards_dir, "*.tar"))):
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                nl = member.name.lower()
                if "pedometer" in nl or ("accel" not in nl and "devicemotion" not in nl):
                    continue
                fh_id = member.name.replace("\\", "/").split("/")[0].strip()
                subj = fh_to_hc.get(fh_id, f"unmapped_{fh_id}")
                try:
                    raw = json.load(tf.extractfile(member))
                except Exception:
                    continue
                if not isinstance(raw, list) or len(raw) < WINDOW_SAMPLES:
                    continue
                ts, accs, gyrs = [], [], []
                for item in raw:
                    if not isinstance(item, dict) or "timestamp" not in item:
                        continue
                    ts.append(float(item["timestamp"]))
                    if "userAcceleration" in item and "gravity" in item:
                        ua, gr = item["userAcceleration"], item["gravity"]
                        accs.append([ua["x"] + gr["x"], ua["y"] + gr["y"], ua["z"] + gr["z"]])
                    elif "x" in item and "y" in item and "z" in item:
                        accs.append([item["x"], item["y"], item["z"]])
                    else:
                        ts.pop()
                        continue
                    rr = item.get("rotationRate")
                    gyrs.append([rr["x"], rr["y"], rr["z"]] if isinstance(rr, dict) else [0.0, 0.0, 0.0])
                if len(ts) < WINDOW_SAMPLES:
                    continue
                t_arr = np.asarray(ts, dtype=np.float64)
                _, acc_100 = resample_irregular(t_arr, np.asarray(accs, dtype=np.float32))
                _, gyr_100 = resample_irregular(t_arr, np.asarray(gyrs, dtype=np.float32))
                if len(acc_100) < WINDOW_SAMPLES:
                    continue
                x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=True, gyro_in_deg=False)
                wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 14. OxIOD (Oxford Inertial Odometry Dataset v2.0, 100 Hz)
# ---------------------------------------------------------------------------
def prepare_oxiod(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    zp = os.path.join(raw_dir, "OxIOD", "Oxford Inertial Odometry Dataset_2.0.zip")
    writer = SubjectSplitShardWriter(out_dir, "oxiod", np.ones(6, dtype=np.uint8), val_ratio, seed)

    if os.path.isfile(zp):
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in sorted(zf.namelist()):
                if "imu" not in os.path.basename(nm).lower() or not nm.lower().endswith(".csv") or nm.startswith("__MACOSX"):
                    continue
                try:
                    arr = pd.read_csv(io.BytesIO(zf.read(nm)), header=None).apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=np.float32)
                except Exception:
                    continue
                if arr.shape[1] < 16 or len(arr) < WINDOW_SAMPLES:
                    continue
                gyr_100 = arr[:, 4:7]
                acc_g = arr[:, 7:10] + arr[:, 10:13]
                x6, _ = standardize_six_axis(acc_g, gyr_100, accel_in_g=True, gyro_in_deg=False)
                wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    parts = nm.split("/")
                    placement = parts[1].lower() if len(parts) > 2 else "smartphone"
                    seq = os.path.splitext(os.path.basename(nm))[0]
                    writer.add(wins, np.full(len(wins), f"{placement}_{seq}", dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 15. PhysioNet Multimodal Gait (Xsens MVN 60 Hz -> 100 Hz)
# ---------------------------------------------------------------------------
def prepare_physionet_mg(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    zp = os.path.join(raw_dir, "PhysioNet-Multimodal-Gait", "multimodal-gait-dataset-1.0.0.zip")
    writer = SubjectSplitShardWriter(out_dir, "physionet_multimodal_gait", np.ones(6, dtype=np.uint8), val_ratio, seed)
    if not os.path.isfile(zp):
        writer.finalize()
        return

    tmp_tar = tempfile.mktemp(prefix="llm4gait_pmg_", suffix=".tar.gz")
    try:
        with zipfile.ZipFile(zp, "r") as zf:
            tar_nm = next((n for n in zf.namelist() if n.endswith("IMU.tar.gz")), None)
            if tar_nm is None:
                writer.finalize()
                return
            with zf.open(tar_nm) as src, open(tmp_tar, "wb") as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
        with tarfile.open(tmp_tar, "r:gz") as tf:
            members = {m.name: m for m in tf.getmembers() if m.isfile()}
            for af in sorted(n for n in members if n.endswith("Segment_Acceleration.csv")):
                trial_dir = os.path.dirname(af)
                gf = f"{trial_dir}/Segment_Angular_Velocity.csv"
                try:
                    df_a = pd.read_csv(tf.extractfile(members[af]))
                    df_g = pd.read_csv(tf.extractfile(members[gf])) if gf in members else None
                except Exception:
                    continue
                if len(df_a) < 128:
                    continue
                segs = [
                    c[:-2]
                    for c in df_a.columns
                    if isinstance(c, str) and c.endswith(" x") and f"{c[:-2]} y" in df_a.columns and f"{c[:-2]} z" in df_a.columns
                ]
                m_sub = re.search(r"(S\d+)", trial_dir, re.I)
                subj = m_sub.group(1).upper() if m_sub else os.path.basename(trial_dir)
                for seg in segs:
                    cols = [f"{seg} x", f"{seg} y", f"{seg} z"]
                    acc = df_a[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
                    gyr = None
                    if df_g is not None and all(c in df_g.columns for c in cols):
                        length = min(len(acc), len(df_g))
                        acc = acc[:length]
                        gyr = df_g[cols].iloc[:length].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
                    acc_100 = resample_uniform(acc, 60.0)
                    gyr_100 = resample_uniform(gyr, 60.0) if gyr is not None else None
                    x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=False, gyro_in_deg=False)
                    wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                    if len(wins):
                        writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    finally:
        if os.path.exists(tmp_tar):
            os.remove(tmp_tar)
    writer.finalize()


# ---------------------------------------------------------------------------
# 16. RNIN-VIO (250 Hz -> 100 Hz)
# ---------------------------------------------------------------------------
def prepare_rnin_vio(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    zp = os.path.join(raw_dir, "RNIN-VIO", "data.zip")
    writer = SubjectSplitShardWriter(out_dir, "rnin_vio", np.ones(6, dtype=np.uint8), val_ratio, seed)

    if os.path.isfile(zp):
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in sorted(zf.namelist()):
                if not nm.lower().endswith(".csv") or nm.startswith("__MACOSX"):
                    continue
                try:
                    df = pd.read_csv(io.BytesIO(zf.read(nm)))
                except Exception:
                    continue
                cols = list(df.columns)
                ax = find_column(cols, [r"acce_x", r"acc[_\s\-\.]*x"])
                ay = find_column(cols, [r"acce_y", r"acc[_\s\-\.]*y"])
                az = find_column(cols, [r"acce_z", r"acc[_\s\-\.]*z"])
                gx = find_column(cols, [r"gyro_x", r"gyr[_\s\-\.]*x"])
                gy = find_column(cols, [r"gyro_y", r"gyr[_\s\-\.]*y"])
                gz = find_column(cols, [r"gyro_z", r"gyr[_\s\-\.]*z"])
                if not (ax and ay and az) or len(df) < 256:
                    continue
                acc_raw = df[[ax, ay, az]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
                gyr_raw = df[[gx, gy, gz]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32) if (gx and gy and gz) else None
                orig_fs = 250.0
                if "times" in df.columns:
                    ts = pd.to_numeric(df["times"], errors="coerce").dropna().to_numpy(dtype=np.float64)
                    if len(ts) > 10:
                        dt = float(np.median(np.diff(ts)))
                        if 1e-4 < dt < 0.1:
                            orig_fs = 1.0 / dt
                acc_100 = resample_uniform(acc_raw, orig_fs)
                gyr_100 = resample_uniform(gyr_raw, orig_fs) if gyr_raw is not None else None
                if len(acc_100) < WINDOW_SAMPLES:
                    continue
                med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=False)
                wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    parts = nm.split("/")
                    seq = "_".join(parts[-3:-1]) if len(parts) >= 3 else os.path.splitext(os.path.basename(nm))[0]
                    writer.add(wins, np.full(len(wins), seq, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 17. Running Drills IMU (Figshare 22117235)
# ---------------------------------------------------------------------------
def prepare_running_drills(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    tp = os.path.join(raw_dir, "Running-Drills-IMU-Figshare-22117235", "running_exercises.tar.gz")
    writer = SubjectSplitShardWriter(out_dir, "running_drills_imu", np.ones(6, dtype=np.uint8), val_ratio, seed)

    if os.path.isfile(tp):
        with tarfile.open(tp, "r:gz") as tf:
            for member in sorted(tf.getmembers(), key=lambda m: m.name):
                if not member.isfile() or not member.name.lower().endswith(".json"):
                    continue
                try:
                    payload = json.loads(tf.extractfile(member).read().decode("utf-8", errors="replace"))
                except Exception:
                    continue
                m_sub = re.search(r"(participant_\d+)", member.name, re.I)
                subj = m_sub.group(1) if m_sub else os.path.splitext(os.path.basename(member.name))[0]
                for sensor in payload.get("datas", []):
                    ad = sensor.get("accData") or {}
                    gd = sensor.get("gyroData") or {}
                    ts_a = np.asarray(ad.get("timeStamp", []), dtype=np.float64)
                    if len(ts_a) < 64:
                        continue
                    acc = np.column_stack([
                        np.asarray(ad.get("xAxisData", []), dtype=np.float32),
                        np.asarray(ad.get("yAxisData", []), dtype=np.float32),
                        np.asarray(ad.get("zAxisData", []), dtype=np.float32),
                    ])
                    if len(acc) != len(ts_a):
                        continue
                    t_sec = (ts_a - ts_a[0]) / 1000.0 if np.nanmax(ts_a) > 1e6 else ts_a
                    _, acc_100 = resample_irregular(t_sec, acc)
                    gyr_100 = None
                    ts_g = np.asarray(gd.get("timeStamp", []), dtype=np.float64)
                    if len(ts_g) >= 64 and len(gd.get("xAxisData", [])) == len(ts_g):
                        gyr = np.column_stack([
                            np.asarray(gd["xAxisData"], dtype=np.float32),
                            np.asarray(gd["yAxisData"], dtype=np.float32),
                            np.asarray(gd["zAxisData"], dtype=np.float32),
                        ])
                        tg_sec = (ts_g - ts_g[0]) / 1000.0 if np.nanmax(ts_g) > 1e6 else ts_g
                        _, gyr_100 = resample_irregular(tg_sec, gyr)
                        length = min(len(acc_100), len(gyr_100))
                        acc_100, gyr_100 = acc_100[:length], gyr_100[:length]
                    if len(acc_100) < WINDOW_SAMPLES:
                        continue
                    med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                    x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
                    wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                    if len(wins):
                        writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 18. Step-Wise Annotated Multi-Gait IMU (Zenodo 15393332, 100 Hz)
# ---------------------------------------------------------------------------
def prepare_stepwise_gait(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    ds_dir = os.path.join(raw_dir, "Step-Wise-Multi-Gait")
    writer = SubjectSplitShardWriter(out_dir, "step_wise_multi_gait", np.ones(6, dtype=np.uint8), val_ratio, seed)

    for fp in sorted(glob.glob(os.path.join(ds_dir, "**", "*_data_*.csv"), recursive=True)):
        try:
            df = pd.read_csv(fp)
        except Exception:
            continue
        if len(df) < WINDOW_SAMPLES:
            continue
        orig_fs = 100.0
        if "time" in df.columns:
            t_sec = pd.to_numeric(df["time"], errors="coerce").to_numpy(dtype=np.float64)
            dt = float(np.nanmedian(np.diff(t_sec)))
            if 0.001 < dt < 0.1:
                orig_fs = 1.0 / dt
        parts = os.path.relpath(fp, ds_dir).split(os.sep)
        subj = parts[-3] if len(parts) >= 3 else os.path.splitext(os.path.basename(fp))[0]
        for dev in ("phone", "watch", "headphone"):
            a_cols = [f"{dev}_accelerometer_{ax}" for ax in ("x", "y", "z")]
            g_cols = [f"{dev}_gyroscope_{ax}" for ax in ("x", "y", "z")]
            if not all(c in df.columns for c in a_cols):
                continue
            acc = df[a_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
            if np.isfinite(acc).all(axis=1).sum() < WINDOW_SAMPLES:
                continue
            acc = np.nan_to_num(acc, nan=0.0)
            gyr = (
                np.nan_to_num(df[g_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32), nan=0.0)
                if all(c in df.columns for c in g_cols)
                else None
            )
            acc_100 = resample_uniform(acc, orig_fs)
            gyr_100 = resample_uniform(gyr, orig_fs) if gyr is not None else None
            med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
            x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=False)
            wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
            if len(wins):
                writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 19. Stroke Rehabilitation IMU (Zenodo 10534054, Xsens DOT 120 Hz)
# ---------------------------------------------------------------------------
def prepare_stroke_rehab(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    raw_zip = os.path.join(raw_dir, "Stroke-Rehab-IMU-Zenodo-10534054", "raw.zip")
    writer = SubjectSplitShardWriter(out_dir, "stroke_rehab_imu", np.ones(6, dtype=np.uint8), val_ratio, seed)

    if os.path.isfile(raw_zip):
        with zipfile.ZipFile(raw_zip, "r") as zf:
            for nm in sorted(zf.namelist()):
                if not nm.lower().endswith(".csv") or "__MACOSX" in nm or "/imu/" not in nm.lower():
                    continue
                parts = nm.split("/")
                subj = next((p.lower() for p in parts if p.lower().startswith("imu")), os.path.splitext(os.path.basename(nm))[0])
                lines = zf.read(nm).decode("utf-8-sig", errors="replace").splitlines()
                hdr_idx = next((i for i, ln in enumerate(lines[:30]) if "Acc_X" in ln or "PacketCounter" in ln), None)
                if hdr_idx is None:
                    continue
                try:
                    df = pd.read_csv(io.StringIO("\n".join(lines[hdr_idx:])))
                except Exception:
                    continue
                acc, gyr = extract_six_axis_from_df(df)
                if acc is None or len(acc) < 128:
                    continue
                orig_fs = 120.0
                if "SampleTimeFine" in df.columns:
                    stf = pd.to_numeric(df["SampleTimeFine"], errors="coerce").dropna().to_numpy(dtype=np.float64)
                    if len(stf) > 10:
                        dt_us = float(np.median(np.diff(stf)))
                        if 1000 < dt_us < 100000:
                            orig_fs = 1e6 / dt_us
                acc_100 = resample_uniform(acc, orig_fs)
                gyr_100 = resample_uniform(gyr, orig_fs) if gyr is not None else None
                med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
                wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 20. TLIO (200 Hz -> 100 Hz)
# ---------------------------------------------------------------------------
def prepare_tlio(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    zp = os.path.join(raw_dir, "TLIO", "golden-new-format-cc-by-nc-with-imus-v1.5.zip")
    writer = SubjectSplitShardWriter(out_dir, "tlio", np.ones(6, dtype=np.uint8), val_ratio, seed)

    if os.path.isfile(zp):
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in sorted(zf.namelist()):
                if not nm.endswith("imu0_resampled.npy"):
                    continue
                seq_id = os.path.basename(os.path.dirname(nm))
                try:
                    arr = np.load(io.BytesIO(zf.read(nm)))
                except Exception:
                    continue
                if arr.ndim != 2 or arr.shape[1] < 7 or len(arr) < 512:
                    continue
                gyr_100 = resample_uniform(arr[:, 1:4].astype(np.float32), 200.0)
                acc_100 = resample_uniform(arr[:, 4:7].astype(np.float32), 200.0)
                x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=False, gyro_in_deg=False)
                wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    writer.add(wins, np.full(len(wins), seq_id, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 21. Uneven Outdoor Gait (Figshare 4892463, 128 Hz -> 100 Hz)
# ---------------------------------------------------------------------------
def prepare_uneven_outdoor(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    zp = os.path.join(raw_dir, "Uneven-Outdoor-Gait-Figshare-4892463", "input data_SD.zip")
    writer = SubjectSplitShardWriter(out_dir, "uneven_outdoor_gait", np.ones(6, dtype=np.uint8), val_ratio, seed)

    if os.path.isfile(zp):
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in sorted(zf.namelist()):
                if not nm.lower().endswith((".csv", ".txt")) or nm.startswith("__MACOSX"):
                    continue
                try:
                    df = pd.read_csv(io.BytesIO(zf.read(nm)), sep=None, engine="python")
                except Exception:
                    continue
                acc, gyr = extract_six_axis_from_df(df)
                if acc is None or len(acc) < 128:
                    continue
                acc_100 = resample_uniform(acc, 128.0)
                gyr_100 = resample_uniform(gyr, 128.0) if gyr is not None else None
                med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=False)
                wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    m_sub = re.search(r"(sub[_-]?\d+|s\d+|p\d+)", nm, re.I)
                    subj = m_sub.group(1) if m_sub else os.path.splitext(os.path.basename(nm))[0]
                    writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 22. Walking Trials IMU (Figshare 27245517, Xsens DOT 60 Hz)
# ---------------------------------------------------------------------------
def prepare_walking_trials(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    zp = os.path.join(raw_dir, "Walking-Trials-IMU-Figshare-27245517", "Walking_Trials_IMU_Figshare_27245517.zip")
    writer = SubjectSplitShardWriter(out_dir, "walking_trials_27245517", np.ones(6, dtype=np.uint8), val_ratio, seed)

    if os.path.isfile(zp):
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in sorted(zf.namelist()):
                if not nm.lower().endswith((".csv", ".txt")) or nm.startswith("__MACOSX"):
                    continue
                lines = zf.read(nm).decode("utf-8-sig", errors="replace").splitlines()
                hdr_idx = next((i for i, ln in enumerate(lines[:20]) if "Acc_X" in ln or "PacketCounter" in ln), 0)
                try:
                    df = pd.read_csv(io.StringIO("\n".join(lines[hdr_idx:])))
                except Exception:
                    continue
                acc, gyr = extract_six_axis_from_df(df)
                if acc is None or len(acc) < 128:
                    continue
                orig_fs = 60.0
                if "SampleTimeFine" in df.columns:
                    stf = pd.to_numeric(df["SampleTimeFine"], errors="coerce").dropna().to_numpy(dtype=np.float64)
                    if len(stf) > 10:
                        dt_us = float(np.median(np.diff(stf)))
                        if 1000 < dt_us < 100000:
                            orig_fs = 1e6 / dt_us
                acc_100 = resample_uniform(acc, orig_fs)
                gyr_100 = resample_uniform(gyr, orig_fs) if gyr is not None else None
                med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
                wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    subj = os.path.splitext(os.path.basename(nm))[0]
                    writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 23. Wearable Motion Capture for Gait (WMCG, Figshare+ 29328746, 100 Hz HDF5)
# ---------------------------------------------------------------------------
def prepare_wmcg(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    import h5py

    zp = os.path.join(raw_dir, "Wearable-MoCap-Figshare-29328746", "WMCG_dataset.zip")
    writer = SubjectSplitShardWriter(out_dir, "wearable_mocap_29328746", np.ones(6, dtype=np.uint8), val_ratio, seed)
    if not os.path.isfile(zp):
        writer.finalize()
        return

    tmp_dir = tempfile.mkdtemp(prefix="llm4gait_wmcg_")
    try:
        with zipfile.ZipFile(zp, "r") as zf:
            h5_member = next((n for n in zf.namelist() if n.endswith(".h5")), None)
            if h5_member is None:
                writer.finalize()
                return
            h5_path = zf.extract(h5_member, tmp_dir)
        with h5py.File(h5_path, "r") as hf:
            parts_grp = hf["participants"]
            for subj in sorted(parts_grp.keys()):
                sg = parts_grp[subj]
                for scene in sorted(sg.keys()):
                    scg = sg[scene]
                    for trial in sorted(scg.keys()):
                        tg = scg[trial]
                        if "imu" not in tg:
                            continue
                        ig = tg["imu"]
                        for s_key in sorted(ig.keys()):
                            if not s_key.startswith("sensor_"):
                                continue
                            s_grp = ig[s_key]
                            if "acc" not in s_grp:
                                continue
                            acc = np.asarray(s_grp["acc"], dtype=np.float32)
                            gyr = np.asarray(s_grp["gyro"], dtype=np.float32) if "gyro" in s_grp else None
                            if acc.ndim != 2 or acc.shape[1] < 3 or len(acc) < WINDOW_SAMPLES:
                                continue
                            acc_100 = resample_uniform(acc[:, :3], 100.0)
                            gyr_100 = resample_uniform(gyr[:, :3], 100.0) if (gyr is not None and gyr.ndim == 2 and gyr.shape[1] >= 3) else None
                            med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                            x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=False)
                            wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                            if len(wins):
                                writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    writer.finalize()


# ---------------------------------------------------------------------------
# 24. WearGait-PD (Synapse syn52540892, APDM Opal 128 Hz -> 100 Hz)
# ---------------------------------------------------------------------------
def prepare_weargait_pd(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    ds_dir = os.path.join(raw_dir, "WearGait-PD")
    writer = SubjectSplitShardWriter(out_dir, "weargait_pd", np.ones(6, dtype=np.uint8), val_ratio, seed)

    for cohort_dir in ("CONTROL PARTICIPANTS", "PD PARTICIPANTS"):
        for root_match in glob.glob(os.path.join(ds_dir, "**", cohort_dir), recursive=True):
            for fp in sorted(glob.glob(os.path.join(root_match, "**", "*.csv"), recursive=True)):
                bn = os.path.basename(fp)
                if "manifest" in bn.lower() or "demo" in bn.lower():
                    continue
                subj = bn.split("_")[0]
                try:
                    df = pd.read_csv(
                        fp,
                        usecols=lambda c: (
                            str(c).endswith(("_Acc_X", "_Acc_Y", "_Acc_Z", "_Gyr_X", "_Gyr_Y", "_Gyr_Z"))
                            or any(k in str(c).lower() for k in ("acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"))
                        ),
                    )
                except Exception:
                    continue
                if len(df) < WINDOW_SAMPLES:
                    continue
                prefixes = []
                seen_p = set()
                for col in df.columns:
                    cs = str(col)
                    if cs.endswith("_Acc_X"):
                        pref = cs[:-6]
                        if pref not in seen_p and all(f"{pref}_Acc_{ax}" in df.columns for ax in ("X", "Y", "Z")):
                            seen_p.add(pref)
                            prefixes.append(pref)
                if prefixes:
                    for pref in prefixes:
                        acc = df[[f"{pref}_Acc_X", f"{pref}_Acc_Y", f"{pref}_Acc_Z"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
                        if np.isnan(acc).mean() > 0.2:
                            continue
                        g_cols = [f"{pref}_Gyr_X", f"{pref}_Gyr_Y", f"{pref}_Gyr_Z"]
                        gyr = df[g_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32) if all(c in df.columns for c in g_cols) else None
                        acc_100 = resample_uniform(acc, 128.0)
                        gyr_100 = resample_uniform(gyr, 128.0) if gyr is not None else None
                        x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=False, gyro_in_deg=False)
                        wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                        if len(wins):
                            writer.add(wins, np.full(len(wins), subj, dtype="U40"))
                else:
                    acc, gyr = extract_six_axis_from_df(df)
                    if acc is None or len(acc) < WINDOW_SAMPLES:
                        continue
                    acc_100 = resample_uniform(acc, 128.0)
                    gyr_100 = resample_uniform(gyr, 128.0) if gyr is not None else None
                    x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=False, gyro_in_deg=False)
                    wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                    if len(wins):
                        writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# 25. whuGAIT (Datasets #1-#8, 50 Hz -> 100 Hz)
# ---------------------------------------------------------------------------
def prepare_whugait(raw_dir: str, out_dir: str, stride: int, val_ratio: float, seed: int) -> None:
    ds_dir = os.path.join(raw_dir, "whuGAIT")
    writer = SubjectSplitShardWriter(out_dir, "whugait", np.ones(6, dtype=np.uint8), val_ratio, seed)

    def _emit_split_axes(mats: List[np.ndarray], subjs: np.ndarray) -> None:
        arr6 = np.stack(mats, axis=-1).astype(np.float32)
        n_rows, t_len, _ = arr6.shape
        if n_rows == 0 or t_len < 64:
            return
        med_norm = float(np.median(np.linalg.norm(arr6[:, :, :3].reshape(-1, 3), axis=1)))
        if med_norm < 3.0:
            arr6[:, :, :3] *= np.float32(GRAVITY_MPS2)
        t_out = t_len * 2
        idx_f = np.linspace(0.0, float(t_len - 1), t_out, dtype=np.float32)
        idx0 = np.floor(idx_f).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, t_len - 1)
        w1 = (idx_f - idx0)[None, :, None].astype(np.float32)
        up = arr6[:, idx0, :] * (1.0 - w1) + arr6[:, idx1, :] * w1
        if t_out == WINDOW_SAMPLES:
            writer.add(up, subjs)
        elif t_out >= WINDOW_SAMPLES * 2:
            wins = np.concatenate([up[:, :WINDOW_SAMPLES, :], up[:, WINDOW_SAMPLES : 2 * WINDOW_SAMPLES, :]], axis=0)
            writer.add(wins, np.concatenate([subjs, subjs], axis=0))
        else:
            writer.add(up[:, :WINDOW_SAMPLES, :], subjs)

    for k in range(1, 7):
        zp = os.path.join(ds_dir, f"Dataset #{k}.zip")
        if not os.path.isfile(zp):
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            names = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")]
            for split in ("train", "test"):
                y_f = next((n for n in names if os.path.basename(n).lower() == f"y_{split}.txt"), None)
                y_sub = None
                if y_f:
                    try:
                        y_sub = np.loadtxt(io.BytesIO(zf.read(y_f)), dtype=np.int64).reshape(-1)
                    except Exception:
                        y_sub = None
                for suf in (("1", "2") if k == 6 else ("",)):
                    fmap = {}
                    for axis in ("acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"):
                        hit = next((n for n in names if os.path.basename(n).lower() == f"{split}_{axis}{suf}.txt"), None)
                        if hit:
                            fmap[axis] = hit
                    if len(fmap) < 6:
                        continue
                    try:
                        mats = [
                            np.loadtxt(io.BytesIO(zf.read(fmap[a])), dtype=np.float32)
                            for a in ("acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z")
                        ]
                    except Exception:
                        continue
                    if not all(m.ndim == 2 for m in mats):
                        continue
                    n_rows = min(m.shape[0] for m in mats)
                    mats = [m[:n_rows] for m in mats]
                    if y_sub is not None and len(y_sub) >= n_rows:
                        subjs = np.array([f"ds{k}_S{int(v):03d}" for v in y_sub[:n_rows]], dtype="U40")
                    else:
                        subjs = np.full(n_rows, f"ds{k}_{split}{suf}", dtype="U40")
                    _emit_split_axes(mats, subjs)

    for zname in ("Dataset #7.zip", "Dataset #8.zip"):
        zp = os.path.join(ds_dir, zname)
        if not os.path.isfile(zp):
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in sorted(zf.namelist()):
                bn = os.path.basename(nm).lower()
                if nm.startswith("__MACOSX") or nm.endswith("/") or not bn.endswith((".txt", ".csv")):
                    continue
                if "y_" in bn or "label" in bn:
                    continue
                try:
                    arr = np.loadtxt(io.BytesIO(zf.read(nm)), dtype=np.float32)
                except Exception:
                    try:
                        arr = pd.read_csv(io.BytesIO(zf.read(nm)), header=None).apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=np.float32)
                    except Exception:
                        continue
                if arr.ndim != 2 or arr.shape[1] < 6:
                    continue
                if arr.shape[1] >= 768:
                    seq_50 = arr[:, :768].reshape(arr.shape[0], 128, 6)
                    wins = np.stack([resample_uniform(s, 50.0)[:WINDOW_SAMPLES] for s in seq_50], axis=0)
                else:
                    acc_100 = resample_uniform(arr[:, 0:3], 50.0)
                    gyr_100 = resample_uniform(arr[:, 3:6], 50.0)
                    med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                    x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=False)
                    wins, _, _ = slice_sliding_windows(x6, WINDOW_SAMPLES, stride)
                if len(wins):
                    subj = f"{os.path.splitext(zname)[0]}_{os.path.splitext(os.path.basename(nm))[0]}"
                    writer.add(wins, np.full(len(wins), subj, dtype="U40"))
    writer.finalize()


# ---------------------------------------------------------------------------
# Registry & CLI
# ---------------------------------------------------------------------------
BUILDERS = {
    "compwalk_acl": prepare_compwalk_acl,
    "daphnet_fog": prepare_daphnet_fog,
    "fallalld": prepare_fallalld,
    "earable_imu": prepare_earable_imu,
    "enabl3s": prepare_enabl3s,
    "fau_sensor_pos": prepare_fau_sensor_pos,
    "pd_fog": prepare_pd_fog,
    "idol": prepare_idol,
    "kfall": prepare_kfall,
    "kuopio_gait": prepare_kuopio_gait,
    "meilod": prepare_meilod,
    "mobilise_d_tvs": prepare_mobilise_d_tvs,
    "mpower": prepare_mpower,
    "oxiod": prepare_oxiod,
    "physionet_mg": prepare_physionet_mg,
    "rnin_vio": prepare_rnin_vio,
    "running_drills": prepare_running_drills,
    "stepwise_gait": prepare_stepwise_gait,
    "stroke_rehab": prepare_stroke_rehab,
    "tlio": prepare_tlio,
    "uneven_outdoor": prepare_uneven_outdoor,
    "walking_trials": prepare_walking_trials,
    "wmcg": prepare_wmcg,
    "weargait_pd": prepare_weargait_pd,
    "whugait": prepare_whugait,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Prepare the 25 LLM4Gait pre-training datasets (100 Hz / 2.56 s)")
    parser.add_argument("--raw_dir", type=str, default="./raw_pretrain", help="Root directory containing the 25 raw pre-training datasets")
    parser.add_argument("--out_dir", type=str, default="./pretrain_data", help="Output root directory (creates train/ and val/ subdirectories)")
    parser.add_argument("--datasets", type=str, default="all", help="Comma-separated subset of the 25 datasets or 'all'")
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE, help="Sliding window stride in samples (default 128 = 50% overlap)")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Subject-disjoint validation fraction (default 0.1)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subject-disjoint train/val split")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    selected = (
        list(BUILDERS.keys())
        if args.datasets.strip().lower() == "all"
        else [s.strip() for s in args.datasets.split(",") if s.strip()]
    )
    for name in selected:
        if name not in BUILDERS:
            raise ValueError(f"Unknown dataset '{name}'. Available ({len(BUILDERS)}): {list(BUILDERS.keys())}")
        print(f"=== Preparing {name} ===", flush=True)
        BUILDERS[name](args.raw_dir, args.out_dir, stride=args.stride, val_ratio=args.val_ratio, seed=args.seed)


if __name__ == "__main__":
    main()
