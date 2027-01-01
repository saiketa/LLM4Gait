"""
Unified preprocessing script for the 8 LLM4Gait downstream instruction-tuning datasets:
  1. ltmm_daily     (LTMM, PhysioNet)               -> y_walking (binary)
  2. gstride        (GSTRIDE, Zenodo)               -> y_frailty (3-class)
  3. clinical_gait  (ClinicalGait, Figshare)        -> y_diagnosis (8-class)
  4. duo_gait       (DUO-GAIT, Zenodo)              -> y_fatigue (binary)
  5. sisfall        (SisFall, HuggingFace)          -> y_fall (binary)
  6. mjff_levodopa  (MJFF, Synapse)                 -> y_any_symptom (binary)
  7. camargo        (Camargo, EPIC Lab / Mendeley)  -> y_locomotion_mode (4-class)
  8. fog_star       (FoG-STAR, Zenodo)              -> y_fog_loc (temporal span [t_start, t_end])

Pipeline:
  - Per-channel linear interpolation for missing/invalid samples
  - Resampling to 100 Hz
  - Physical unit standardization (acceleration in m/s^2, angular velocity in rad/s)
  - 6-axis layout [ax, ay, az, gx, gy, gz] with binary channel_mask (zero-padded missing axes)
  - 2.56-second windows (256 samples) with 50% overlap (stride = 128 samples)
  - Strict subject-disjoint 70% / 15% / 15% split saved to <out_dir>/<task_slug>/{train,val,test}.npz
"""

from __future__ import annotations

import argparse
import glob
import io
import math
import os
import re
import struct
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import signal

from configs.tasks import GRAVITY_MPS2, SAMPLE_RATE_HZ, WINDOW_SAMPLES

DEFAULT_STRIDE = WINDOW_SAMPLES // 2  # 128 samples (50% overlap)
DEG_TO_RAD = math.pi / 180.0
MIN_FOG_FRAMES = 13                   # >= 0.13 s within a 2.56 s window

CLINICAL_GAIT_CLASSES: Tuple[str, ...] = (
    "anterior cruciate ligament injury",
    "cerebrovascular accident",
    "healthy subject",
    "hip osteoarthritis",
    "knee osteoarthritis",
    "parkinson disease",
    "radiation-induced leukoencephalopathy",
    "toxic peripheral neuropathy",
)
CLINICAL_GAIT_INDEX: Dict[str, int] = {name: i for i, name in enumerate(CLINICAL_GAIT_CLASSES)}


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


def resample_uniform(data: np.ndarray, source_hz: float, target_hz: float = float(SAMPLE_RATE_HZ)) -> np.ndarray:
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
    tensor = np.zeros((n_steps, 6), dtype=np.float32)
    mask = np.zeros((6,), dtype=np.uint8)
    n_acc = min(3, acc.shape[1])
    tensor[:, :n_acc] = acc[:, :n_acc]
    mask[:n_acc] = 1
    if gyro is not None and len(gyro) == n_steps:
        gyr = np.asarray(gyro, dtype=np.float32)
        if gyro_in_deg:
            gyr = gyr * np.float32(DEG_TO_RAD)
        n_gyr = min(3, gyr.shape[1])
        tensor[:, 3 : 3 + n_gyr] = gyr[:, :n_gyr]
        mask[3 : 3 + n_gyr] = 1
    return tensor, mask


def extract_sliding_windows(
    signal_6ch: np.ndarray,
    win_len: int = WINDOW_SAMPLES,
    stride: int = DEFAULT_STRIDE,
) -> np.ndarray:
    """Slice (T, 6) signal into (N, 256, 6) windows."""
    if signal_6ch.shape[0] < win_len:
        return np.empty((0, win_len, 6), dtype=np.float32)
    starts = np.arange(0, signal_6ch.shape[0] - win_len + 1, stride, dtype=np.int64)
    idx = starts[:, None] + np.arange(win_len, dtype=np.int64)[None, :]
    return signal_6ch[idx].astype(np.float32, copy=False)


def match_column(columns: Sequence[str], patterns: Sequence[str]) -> Optional[str]:
    lower_map = {str(c).strip().lower(): c for c in columns}
    for pat in patterns:
        for lc, orig in lower_map.items():
            if re.search(pat, lc):
                return orig
    return None


def extract_imu_columns(df: pd.DataFrame) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    cols = list(df.columns)
    ax = match_column(cols, [r"acc[_\s\-\.]*x", r"accel.*x", r"(^|_)ax$", r"freeacc_x"])
    ay = match_column(cols, [r"acc[_\s\-\.]*y", r"accel.*y", r"(^|_)ay$", r"freeacc_y"])
    az = match_column(cols, [r"acc[_\s\-\.]*z", r"accel.*z", r"(^|_)az$", r"freeacc_z"])
    if not (ax and ay and az):
        return None, None
    acc = df[[ax, ay, az]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    gx = match_column(cols, [r"gyr[o]?[_\s\-\.]*x", r"gyro.*x", r"(^|_)gx$", r"angvel.*x"])
    gy = match_column(cols, [r"gyr[o]?[_\s\-\.]*y", r"gyro.*y", r"(^|_)gy$", r"angvel.*y"])
    gz = match_column(cols, [r"gyr[o]?[_\s\-\.]*z", r"gyro.*z", r"(^|_)gz$", r"angvel.*z"])
    gyr = (
        df[[gx, gy, gz]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        if (gx and gy and gz)
        else None
    )
    return acc, gyr


def detect_walking_bouts(
    windows_acc: np.ndarray,
    fs: float = float(SAMPLE_RATE_HZ),
    std_thresh: float = 0.8,
    band_ratio_thresh: float = 0.35,
) -> np.ndarray:
    """Detect walking bouts from 3-axis accelerometer windows via dynamic std and 0.7-3.5 Hz spectral ratio."""
    if len(windows_acc) == 0:
        return np.empty((0,), dtype=np.int64)
    mag = np.linalg.norm(windows_acc, axis=-1)
    dyn = mag - mag.mean(axis=-1, keepdims=True)
    std = dyn.std(axis=-1)
    freqs = np.fft.rfftfreq(dyn.shape[-1], d=1.0 / fs)
    psd = np.abs(np.fft.rfft(dyn, axis=-1)) ** 2
    walk_band = (freqs >= 0.7) & (freqs <= 3.5)
    walk_ratio = psd[:, walk_band].sum(axis=-1) / (psd[:, 1:].sum(axis=-1) + 1e-8)
    return ((std >= std_thresh) & (walk_ratio >= band_ratio_thresh)).astype(np.int64)


# ---------------------------------------------------------------------------
# Subject-disjoint 70 / 15 / 15 split writer
# ---------------------------------------------------------------------------
class SubjectSplitArchiveWriter:
    """Collects per-task records and writes subject-disjoint train/val/test .npz archives."""

    def __init__(
        self,
        out_root: str,
        task_slug: str,
        target_field: str,
        channel_mask: np.ndarray,
        seed: int = 42,
        max_windows_per_shard: int = 200_000,
    ):
        self.task_dir = os.path.join(out_root, task_slug)
        self.task_slug = task_slug
        self.target_field = target_field
        self.channel_mask = np.asarray(channel_mask, dtype=np.uint8)
        self.seed = seed
        self.max_windows_per_shard = max_windows_per_shard
        self._x_parts: List[np.ndarray] = []
        self._y_parts: List[np.ndarray] = []
        self._s_parts: List[np.ndarray] = []

    def append(self, windows: np.ndarray, targets: np.ndarray, subjects: np.ndarray) -> None:
        if len(windows) == 0:
            return
        self._x_parts.append(np.asarray(windows, dtype=np.float32))
        self._y_parts.append(np.asarray(targets))
        self._s_parts.append(np.asarray(subjects).astype(str))

    def _save_split(self, split_name: str, x: np.ndarray, y: np.ndarray, s: np.ndarray) -> None:
        os.makedirs(self.task_dir, exist_ok=True)
        n = len(x)
        if n <= self.max_windows_per_shard:
            out_path = os.path.join(self.task_dir, f"{split_name}.npz")
            np.savez_compressed(
                out_path,
                X=x,
                **{self.target_field: y},
                subject_id=s,
                channel_mask=self.channel_mask,
            )
            return
        for shard_idx, start in enumerate(range(0, n, self.max_windows_per_shard)):
            end = min(n, start + self.max_windows_per_shard)
            out_path = os.path.join(self.task_dir, f"{split_name}_part{shard_idx:02d}.npz")
            np.savez_compressed(
                out_path,
                X=x[start:end],
                **{self.target_field: y[start:end]},
                subject_id=s[start:end],
                channel_mask=self.channel_mask,
            )

    def finalize(self) -> None:
        if not self._x_parts:
            print(f"  [SKIP] {self.task_slug}: no valid windows extracted.", flush=True)
            return
        all_x = np.concatenate(self._x_parts, axis=0)
        all_y = np.concatenate(self._y_parts, axis=0)
        all_s = np.concatenate(self._s_parts, axis=0)

        # Drop unlabeled classification samples (target < 0) while preserving localization spans
        if all_y.ndim == 1 and np.issubdtype(all_y.dtype, np.integer):
            valid = all_y >= 0
            all_x, all_y, all_s = all_x[valid], all_y[valid], all_s[valid]

        unique_subjects = np.unique(all_s)
        rng = np.random.default_rng(self.seed)
        shuffled = rng.permutation(unique_subjects)
        n_subj = len(shuffled)
        n_train = max(1, int(round(0.70 * n_subj)))
        n_val = max(1, int(round(0.15 * n_subj))) if n_subj >= 3 else 0
        if n_train + n_val >= n_subj and n_subj >= 3:
            n_train = n_subj - 2
            n_val = 1

        split_subjects = {
            "train": set(shuffled[:n_train].tolist()),
            "val": set(shuffled[n_train : n_train + n_val].tolist()),
            "test": set(shuffled[n_train + n_val :].tolist()),
        }
        summary = []
        for split_name, subj_set in split_subjects.items():
            mask = np.isin(all_s, list(subj_set))
            self._save_split(split_name, all_x[mask], all_y[mask], all_s[mask])
            summary.append(f"{split_name}={int(mask.sum()):,} ({len(subj_set)} subj)")
        print(f"  [DONE] {self.task_slug}: " + " | ".join(summary), flush=True)


# ---------------------------------------------------------------------------
# 1. LTMM (Walking Detection, binary)
# ---------------------------------------------------------------------------
def build_ltmm_daily(raw_root: str, out_root: str, stride: int, seed: int) -> None:
    import wfdb

    ds_dir = os.path.join(raw_root, "LTMM")
    if not os.path.isdir(ds_dir):
        ds_dir = os.path.join(raw_root, "ltmm")
    writer = SubjectSplitArchiveWriter(out_root, "ltmm_daily", "y_walking", np.ones(6, dtype=np.uint8), seed=seed)
    rng = np.random.default_rng(seed)

    for hea_path in sorted(glob.glob(os.path.join(ds_dir, "*.hea"))):
        rec_base = os.path.splitext(hea_path)[0]
        rec_id = os.path.basename(rec_base).upper()
        try:
            rec = wfdb.rdrecord(rec_base)
        except Exception:
            continue
        sig = rec.p_signal.astype(np.float32)
        fs = float(rec.fs)
        acc_100 = resample_uniform(sig[:, :3], fs)
        gyr_100 = resample_uniform(sig[:, 3:6], fs) if sig.shape[1] >= 6 else None
        x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=True, gyro_in_deg=True)
        wins = extract_sliding_windows(x6, WINDOW_SAMPLES, stride)
        if len(wins) == 0:
            continue
        y_walk = detect_walking_bouts(wins[:, :, :3])
        walk_idx = np.where(y_walk == 1)[0]
        nonwalk_idx = np.where(y_walk == 0)[0]
        max_nonwalk = max(len(walk_idx), 500)
        if len(nonwalk_idx) > max_nonwalk:
            nonwalk_idx = rng.choice(nonwalk_idx, size=max_nonwalk, replace=False)
        keep = np.sort(np.concatenate([walk_idx, nonwalk_idx]))
        writer.append(wins[keep], y_walk[keep], np.full(len(keep), rec_id))
    writer.finalize()


# ---------------------------------------------------------------------------
# 2. GSTRIDE (Frailty Assessment, 3-class: 0=robust, 1=prefrail, 2=frail)
# ---------------------------------------------------------------------------
def build_gstride(raw_root: str, out_root: str, stride: int, seed: int) -> None:
    ds_dir = os.path.join(raw_root, "GSTRIDE")
    xlsx_path = os.path.join(ds_dir, "GSTRIDE_DDBB.xlsx")
    imu_dir = os.path.join(ds_dir, "GSTRIDE_database", "_IMU")
    df_meta = pd.read_excel(xlsx_path)

    id_col = match_column(list(df_meta.columns), [r"^id$", r"volunt", r"code", r"subject"])
    frail_col = match_column(list(df_meta.columns), [r"frail", r"fragil", r"fried"])
    frailty_map: Dict[str, int] = {}
    for _, row in df_meta.iterrows():
        sid = str(row[id_col]).strip() if id_col else ""
        if not sid or sid == "nan" or not frail_col or pd.isna(row[frail_col]):
            continue
        token = str(row[frail_col]).strip().lower()
        if token in ("0", "robust", "non-frail", "no"):
            frailty_map[sid] = 0
        elif token in ("1", "prefrail", "pre-frail"):
            frailty_map[sid] = 1
        elif token in ("2", "frail", "yes", "si"):
            frailty_map[sid] = 2

    writer = SubjectSplitArchiveWriter(out_root, "gstride", "y_frailty", np.ones(6, dtype=np.uint8), seed=seed)
    for fp in sorted(glob.glob(os.path.join(imu_dir, "**", "*.*"), recursive=True)):
        if not fp.lower().endswith((".csv", ".txt")):
            continue
        stem = os.path.splitext(os.path.basename(fp))[0]
        sid = next((k for k in frailty_map if k in stem), stem)
        label = frailty_map.get(sid, -1)
        if label < 0:
            continue
        try:
            df = pd.read_csv(fp, sep=None, engine="python")
        except Exception:
            continue
        acc, gyr = extract_imu_columns(df)
        if acc is None or len(acc) < WINDOW_SAMPLES:
            continue
        t_col = match_column(list(df.columns), [r"^time", r"timestamp", r"^t$"])
        if t_col is not None:
            t_sec = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=np.float64)
            if np.nanmax(t_sec) > 1e6:
                t_sec = (t_sec - t_sec[0]) / 1000.0
            _, acc_100 = resample_irregular(t_sec, acc)
            _, gyr_100 = resample_irregular(t_sec, gyr) if gyr is not None else (None, None)
        else:
            acc_100 = resample_uniform(acc, 104.0)
            gyr_100 = resample_uniform(gyr, 104.0) if gyr is not None else None
        med_norm = float(np.median(np.linalg.norm(acc_100, axis=1))) if len(acc_100) else GRAVITY_MPS2
        x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
        wins = extract_sliding_windows(x6, WINDOW_SAMPLES, stride)
        writer.append(wins, np.full(len(wins), label, dtype=np.int64), np.full(len(wins), sid))
    writer.finalize()


# ---------------------------------------------------------------------------
# 3. ClinicalGait (Clinical Disease Diagnosis, 8-class)
# ---------------------------------------------------------------------------
def build_clinical_gait(raw_root: str, out_root: str, stride: int, seed: int) -> None:
    import json

    ds_dir = os.path.join(raw_root, "ClinicalGait")
    zip_path = os.path.join(ds_dir, "dataset.zip")
    if not os.path.isfile(zip_path):
        zip_path = os.path.join(raw_root, "Clinical-Gait-Figshare-28806086", "dataset.zip")

    writer = SubjectSplitArchiveWriter(out_root, "clinical_gait", "y_diagnosis", np.ones(6, dtype=np.uint8), seed=seed)
    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = [n for n in zf.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")]
        json_set = {n for n in entries if n.lower().endswith(".json")}
        sig_files = [n for n in entries if n.lower().endswith((".txt", ".csv"))]

        for sf in sorted(sig_files):
            stem = os.path.splitext(sf)[0]
            diag_name = sf.split("/")[-2] if "/" in sf else "unknown"
            subj = os.path.basename(stem)
            if (stem + ".json") in json_set:
                try:
                    jdata = json.loads(zf.read(stem + ".json").decode("utf-8", errors="ignore"))
                    diag_name = str(
                        jdata.get("Pathology") or jdata.get("pathology") or jdata.get("Cohort") or diag_name
                    )
                    subj = str(jdata.get("Subject") or jdata.get("SubjectID") or subj)
                except Exception:
                    pass
            label = CLINICAL_GAIT_INDEX.get(diag_name.strip().lower(), -1)
            if label < 0:
                continue
            try:
                df = pd.read_csv(io.BytesIO(zf.read(sf)), sep=None, engine="python")
            except Exception:
                continue
            acc, gyr = extract_imu_columns(df)
            if acc is None or len(acc) < 128:
                continue
            acc_100 = resample_uniform(acc, 100.0)
            gyr_100 = resample_uniform(gyr, 100.0) if gyr is not None else None
            med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
            x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
            wins = extract_sliding_windows(x6, WINDOW_SAMPLES, stride)
            writer.append(wins, np.full(len(wins), label, dtype=np.int64), np.full(len(wins), subj))
    writer.finalize()


# ---------------------------------------------------------------------------
# 4. DUO-GAIT (Fatigue Detection, binary)
# ---------------------------------------------------------------------------
def build_duo_gait(raw_root: str, out_root: str, stride: int, seed: int) -> None:
    ds_dir = os.path.join(raw_root, "DUO-GAIT")
    search_root = os.path.join(ds_dir, "interim")
    if not os.path.isdir(search_root):
        search_root = ds_dir

    writer = SubjectSplitArchiveWriter(out_root, "duo_gait", "y_fatigue", np.ones(6, dtype=np.uint8), seed=seed)
    for fp in sorted(glob.glob(os.path.join(search_root, "**", "*.csv"), recursive=True)):
        low = fp.lower()
        if "nonfatig" in low or "_nf" in low or "prefatig" in low:
            label = 0
        elif "fatig" in low or "_f_" in low or "_f." in low:
            label = 1
        else:
            continue
        try:
            df = pd.read_csv(fp)
        except Exception:
            continue
        acc, gyr = extract_imu_columns(df)
        if acc is None or len(acc) < WINDOW_SAMPLES:
            continue
        acc_100 = resample_uniform(acc, 128.0)
        gyr_100 = resample_uniform(gyr, 128.0) if gyr is not None else None
        med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
        x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
        wins = extract_sliding_windows(x6, WINDOW_SAMPLES, stride)
        m_sub = re.search(r"(sub[_-]?\d+|s\d+|p\d+)", fp, re.I)
        subj = m_sub.group(1) if m_sub else os.path.splitext(os.path.basename(fp))[0]
        writer.append(wins, np.full(len(wins), label, dtype=np.int64), np.full(len(wins), subj))
    writer.finalize()


# ---------------------------------------------------------------------------
# 5. SisFall (Acute Fall Detection, binary)
# ---------------------------------------------------------------------------
def build_sisfall(raw_root: str, out_root: str, stride: int, seed: int) -> None:
    zip_path = os.path.join(raw_root, "SisFall", "SisFall_dataset.zip")
    acc_scale_g = (2.0 * 16.0) / (2**13)
    gyr_scale_dps = (2.0 * 2000.0) / (2**16)

    writer = SubjectSplitArchiveWriter(out_root, "sisfall", "y_fall", np.ones(6, dtype=np.uint8), seed=seed)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for nm in sorted(zf.namelist()):
            bn = os.path.basename(nm)
            if not bn.lower().endswith(".txt") or nm.startswith("__MACOSX"):
                continue
            m = re.match(r"^([DF]\d+)_([SE][A-Z]\d+)_R\d+\.txt$", bn, re.I)
            if not m:
                continue
            label = 1 if m.group(1).upper().startswith("F") else 0
            subj = m.group(2).upper()
            try:
                raw_txt = zf.read(nm).decode("utf-8", errors="ignore").replace(";", "")
                arr = np.loadtxt(io.StringIO(raw_txt), delimiter=",", dtype=np.float32)
            except Exception:
                continue
            if arr.ndim != 2 or arr.shape[1] < 6 or len(arr) < 512:
                continue
            acc_100 = resample_uniform(arr[:, 0:3] * acc_scale_g, 200.0)
            gyr_100 = resample_uniform(arr[:, 3:6] * gyr_scale_dps, 200.0)
            x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=True, gyro_in_deg=True)
            wins = extract_sliding_windows(x6, WINDOW_SAMPLES, stride)
            writer.append(wins, np.full(len(wins), label, dtype=np.int64), np.full(len(wins), subj))
    writer.finalize()


# ---------------------------------------------------------------------------
# 6. MJFF (Parkinsonian Motor Symptom Detection, binary, tri-axial accel)
# ---------------------------------------------------------------------------
def build_mjff(raw_root: str, out_root: str, stride: int, seed: int) -> None:
    ds_dir = os.path.join(raw_root, "MJFF")
    if not os.path.isdir(ds_dir):
        ds_dir = os.path.join(raw_root, "MJFF-Levodopa-Response")
    tables_dir = os.path.join(ds_dir, "tables")
    data_dir = os.path.join(ds_dir, "LDOPA_DATA")

    dfs = [
        pd.read_csv(os.path.join(tables_dir, fn), low_memory=False)
        for fn in ("Task_Scores_Part_I.csv", "Task_Scores_Part_II.csv")
        if os.path.isfile(os.path.join(tables_dir, fn))
    ]
    intervals: Dict[str, List[Tuple[float, float, int]]] = {}
    if dfs:
        scores = pd.concat(dfs, ignore_index=True)
        scores["score_num"] = pd.to_numeric(scores["score"], errors="coerce")
        scores["phenotype_l"] = scores["phenotype"].astype(str).str.strip().str.lower()
        scores["ts_s"] = pd.to_numeric(scores["timestamp_start"], errors="coerce")
        scores["ts_e"] = pd.to_numeric(scores["timestamp_end"], errors="coerce")
        piv = scores.dropna(subset=["subject_id", "ts_s", "ts_e", "score_num"]).pivot_table(
            index=["subject_id", "ts_s", "ts_e"], columns="phenotype_l", values="score_num", aggfunc="max"
        ).reset_index()
        for _, row in piv.iterrows():
            sid = str(row["subject_id"]).strip()
            flags = [
                int(float(row[k]) > 0)
                for k in ("tremor", "bradykinesia", "dyskinesia")
                if k in row and pd.notna(row[k])
            ]
            if not flags:
                continue
            intervals.setdefault(sid, []).append((float(row["ts_s"]), float(row["ts_e"]), int(any(flags))))

    mask_3ch = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    writer = SubjectSplitArchiveWriter(out_root, "mjff_levodopa", "y_any_symptom", mask_3ch, seed=seed)
    sensor_folders = (
        "Shimmer_Back", "Shimmer_LeftAnkle", "Shimmer_RightAnkle",
        "Shimmer_LeftWrist", "Shimmer_RightWrist", "GENEActiv",
    )
    for sf in sensor_folders:
        s_dir = os.path.join(data_dir, sf)
        if not os.path.isdir(s_dir):
            continue
        files = sorted(glob.glob(os.path.join(s_dir, "**", "*.txt"), recursive=True) + glob.glob(os.path.join(s_dir, "**", "*.csv"), recursive=True))
        for fp in files:
            if "manifest" in os.path.basename(fp).lower():
                continue
            parent = os.path.basename(os.path.dirname(fp))
            m_ny = re.match(r"patient(\d+)_ny$", parent, re.I)
            m_bos = re.match(r"patient(\d+)$", parent, re.I)
            sid = f"{int(m_ny.group(1))}_NYC" if m_ny else (f"{int(m_bos.group(1))}_BOS" if m_bos else None)
            if sid not in intervals:
                continue
            try:
                sep = "\t" if fp.lower().endswith(".txt") else ","
                df = pd.read_csv(fp, sep=sep, low_memory=False)
            except Exception:
                continue
            if df.shape[1] < 4 or len(df) < 128:
                continue
            tcol = match_column(list(df.columns), [r"timestamp"]) or df.columns[0]
            t_sec = pd.to_numeric(df[tcol], errors="coerce").to_numpy(dtype=np.float64)
            acc = df.iloc[:, 1:4].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
            good = np.isfinite(t_sec) & np.isfinite(acc).all(axis=1)
            if good.sum() < 128:
                continue
            t_sec, acc = t_sec[good], acc[good]
            t_min, t_max = float(t_sec[0]), float(t_sec[-1])
            for t0, t1, any_sym in intervals[sid]:
                if t1 < t_min or t0 > t_max:
                    continue
                i0 = int(np.searchsorted(t_sec, t0, side="left"))
                i1 = int(np.searchsorted(t_sec, t1, side="right"))
                if i1 - i0 < 64:
                    continue
                _, acc_100 = resample_irregular(t_sec[i0:i1], acc[i0:i1])
                if len(acc_100) < WINDOW_SAMPLES:
                    continue
                med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                x6, _ = standardize_six_axis(acc_100, None, accel_in_g=(med_norm < 3.0))
                wins = extract_sliding_windows(x6, WINDOW_SAMPLES, stride)
                writer.append(wins, np.full(len(wins), any_sym, dtype=np.int64), np.full(len(wins), sid))
    writer.finalize()


# ---------------------------------------------------------------------------
# 7. Camargo (Locomotion Recognition, 4-class: 0=level ground, 1=treadmill, 2=stairs, 3=ramp)
# ---------------------------------------------------------------------------
def build_camargo(raw_root: str, out_root: str, stride: int, seed: int) -> None:
    import scipy.io as sio

    ds_dir = os.path.join(raw_root, "Camargo")
    if not os.path.isdir(ds_dir):
        ds_dir = os.path.join(raw_root, "Camargo-Biomechanics")

    writer = SubjectSplitArchiveWriter(out_root, "camargo", "y_locomotion_mode", np.ones(6, dtype=np.uint8), seed=seed)
    for fp in sorted(glob.glob(os.path.join(ds_dir, "AB*", "**", "imu", "*.mat"), recursive=True)):
        low = fp.lower()
        if "level" in low:
            mode_id = 0
        elif "treadmill" in low:
            mode_id = 1
        elif "stair" in low:
            mode_id = 2
        elif "ramp" in low:
            mode_id = 3
        else:
            continue
        subj = os.path.relpath(fp, ds_dir).split(os.sep)[0]
        try:
            mat = sio.loadmat(fp)
            ws = mat.get("__function_workspace__")
            if ws is None:
                continue
            raw_bytes = ws.tobytes()
            pos, cols = 0, []
            while True:
                idx = raw_bytes.find(b"\x09\x00\x00\x00", pos)
                if idx < 0 or idx + 8 > len(raw_bytes):
                    break
                sz = struct.unpack("<I", raw_bytes[idx + 4 : idx + 8])[0]
                if 512 <= sz <= len(raw_bytes) - idx - 8 and sz % 8 == 0:
                    arr = np.frombuffer(raw_bytes[idx + 8 : idx + 8 + sz], dtype="<f8")
                    if np.isfinite(arr).all():
                        cols.append(arr)
                        pos = idx + 8 + sz
                        continue
                pos = idx + 4
            if len(cols) < 7:
                continue
            lens = [len(c) for c in cols]
            dom_len = max(set(lens), key=lens.count)
            cols = [c for c in cols if len(c) == dom_len]
            n_imus = min((len(cols) - 1) // 6, 4)
            for i in range(n_imus):
                base = 1 + i * 6
                acc = np.column_stack(cols[base : base + 3]).astype(np.float32)
                gyr = np.column_stack(cols[base + 3 : base + 6]).astype(np.float32)
                acc_100 = resample_uniform(acc, 200.0)
                gyr_100 = resample_uniform(gyr, 200.0)
                med_norm = float(np.median(np.linalg.norm(acc_100, axis=1)))
                x6, _ = standardize_six_axis(acc_100, gyr_100, accel_in_g=(med_norm < 3.0), gyro_in_deg=True)
                wins = extract_sliding_windows(x6, WINDOW_SAMPLES, stride)
                writer.append(wins, np.full(len(wins), mode_id, dtype=np.int64), np.full(len(wins), subj))
        except Exception:
            continue
    writer.finalize()


# ---------------------------------------------------------------------------
# 8. FoG-STAR (Freezing of Gait Temporal Event Localization)
# ---------------------------------------------------------------------------
def _longest_fog_interval(fog_mask: np.ndarray, dt_s: float = 1.0 / SAMPLE_RATE_HZ) -> Tuple[float, float]:
    if int(fog_mask.sum()) < MIN_FOG_FRAMES:
        return -1.0, -1.0
    padded = np.concatenate([[0], fog_mask.astype(np.int8), [0]])
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    best = int(np.argmax(ends - starts))
    if int(ends[best] - starts[best]) < MIN_FOG_FRAMES:
        return -1.0, -1.0
    return float(starts[best] * dt_s), float(ends[best] * dt_s)


def build_fog_star(raw_root: str, out_root: str, stride: int, seed: int) -> None:
    ds_dir = os.path.join(raw_root, "FoG-STAR")
    csv_files = sorted(glob.glob(os.path.join(ds_dir, "**", "*.csv"), recursive=True))
    if not csv_files:
        raise FileNotFoundError(f"No FoG-STAR CSV found under {ds_dir}")

    df = pd.read_csv(csv_files[0])
    dt_s = 1.0 / float(SAMPLE_RATE_HZ)
    sensors = ("ankleL", "ankleR", "back", "wrist")
    writer = SubjectSplitArchiveWriter(out_root, "fog_star", "y_fog_loc", np.ones(6, dtype=np.uint8), seed=seed)

    for (sid, _, _), grp in df.groupby(["subjectID", "sessionID", "taskID"], sort=True):
        ts = grp["timestamp"].to_numpy(dtype=np.float64)
        fog = grp["fog"].to_numpy(dtype=np.float64)
        subj = f"S{int(sid):02d}"
        for pref in sensors:
            acc = grp[[f"{pref}_acc_x", f"{pref}_acc_y", f"{pref}_acc_z"]].to_numpy(dtype=np.float64) * GRAVITY_MPS2
            gyr = grp[[f"{pref}_gyro_x", f"{pref}_gyro_y", f"{pref}_gyro_z"]].to_numpy(dtype=np.float64) * DEG_TO_RAD
            valid = np.isfinite(ts) & np.isfinite(fog) & np.all(np.isfinite(acc), axis=1) & np.all(np.isfinite(gyr), axis=1)
            if valid.sum() < 30:
                continue
            t_v, a_v, g_v, f_v = ts[valid], acc[valid], gyr[valid], fog[valid]
            order = np.argsort(t_v, kind="mergesort")
            t_v, a_v, g_v, f_v = t_v[order], a_v[order], g_v[order], f_v[order]
            keep = np.concatenate([[True], np.diff(t_v) > 1e-6])
            t_v, a_v, g_v, f_v = t_v[keep], a_v[keep], g_v[keep], f_v[keep]
            split_pts = np.flatnonzero(np.diff(t_v) > 0.25) + 1
            bounds = np.concatenate([[0], split_pts, [len(t_v)]])
            for a, b in zip(bounds[:-1], bounds[1:]):
                t_seg = t_v[a:b]
                if len(t_seg) < 20 or (t_seg[-1] - t_seg[0]) < (WINDOW_SAMPLES - 1) * dt_s:
                    continue
                n_grid = int(np.floor((t_seg[-1] - t_seg[0]) / dt_s)) + 1
                if n_grid < WINDOW_SAMPLES:
                    continue
                t_grid = t_seg[0] + np.arange(n_grid, dtype=np.float64) * dt_s
                sig = np.empty((n_grid, 6), dtype=np.float32)
                for ch in range(3):
                    sig[:, ch] = np.interp(t_grid, t_seg, a_v[a:b, ch]).astype(np.float32)
                    sig[:, ch + 3] = np.interp(t_grid, t_seg, g_v[a:b, ch]).astype(np.float32)
                nn = np.clip(np.searchsorted(t_seg, t_grid, side="left"), 0, len(t_seg) - 1)
                prev = np.clip(nn - 1, 0, len(t_seg) - 1)
                nn = np.where(np.abs(t_grid - t_seg[prev]) < np.abs(t_grid - t_seg[nn]), prev, nn)
                fog_100 = (f_v[a:b][nn] > 0.5).astype(np.uint8)

                starts = np.arange(0, n_grid - WINDOW_SAMPLES + 1, stride, dtype=np.int64)
                idx = starts[:, None] + np.arange(WINDOW_SAMPLES, dtype=np.int64)[None, :]
                wins = sig[idx]
                fog_wins = fog_100[idx]
                spans = np.array([_longest_fog_interval(fw, dt_s) for fw in fog_wins], dtype=np.float32)
                writer.append(wins, spans, np.full(len(wins), subj))
    writer.finalize()


BUILDERS = {
    "ltmm_daily": build_ltmm_daily,
    "gstride": build_gstride,
    "clinical_gait": build_clinical_gait,
    "duo_gait": build_duo_gait,
    "sisfall": build_sisfall,
    "mjff_levodopa": build_mjff,
    "camargo": build_camargo,
    "fog_star": build_fog_star,
}


def parse_args():
    p = argparse.ArgumentParser("Prepare the 8 LLM4Gait Downstream Instruction-Tuning Datasets")
    p.add_argument("--raw_dir", type=str, required=True, help="Root folder containing downloaded raw datasets")
    p.add_argument("--out_dir", type=str, required=True, help="Output folder for standardized train/val/test .npz files")
    p.add_argument("--datasets", type=str, default="all", help="Comma-separated subset of the 8 tasks or 'all'")
    p.add_argument("--stride", type=int, default=DEFAULT_STRIDE, help="Sliding window stride in samples (default 128 = 50% overlap)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for subject-disjoint 70/15/15 split")
    return p.parse_args()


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
            raise ValueError(f"Unknown dataset '{name}'. Available: {list(BUILDERS.keys())}")
        print(f"=== Preparing {name} ===", flush=True)
        BUILDERS[name](args.raw_dir, args.out_dir, stride=args.stride, seed=args.seed)


if __name__ == "__main__":
    main()
