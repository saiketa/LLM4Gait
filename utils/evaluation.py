"""
Plain-text output parsers, task metrics, and unified autoregressive evaluator
for all 8 LLM4Gait downstream benchmark tasks.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence

import numpy as np
import sklearn.metrics as skm
import torch

_DECIMAL_PATTERN = re.compile(r"\d+(?:\.\d+)?")


def decode_classification_reply(reply_text: str, task_type: str, option_to_class_id: Dict[str, int]) -> int:
    """Extract discrete class index from generated plain-text answer (`Yes`/`No` or `(A)`..`(H)`)."""
    tail = reply_text.split("Answer:")[-1].split("<|endoftext|>")[0].strip()
    if task_type == "binary":
        lowered = tail.lower()
        if lowered.startswith("yes"):
            return 1
        if lowered.startswith("no"):
            return 0
        return -1
    hit = re.search(r"\(?([A-Z])\)?", tail)
    if hit:
        key = f"({hit.group(1)})"
        if key in option_to_class_id:
            return option_to_class_id[key]
    return 0


def decode_span_reply(reply_text: str):
    """Extract `(t_start, t_end, parsed_ok)` from generated FoG-STAR temporal localization text."""
    cleaned = reply_text.split("<|endoftext|>")[0].strip().lower()
    if not cleaned:
        return -1.0, -1.0, False
    if "none" in cleaned or "absent" in cleaned or cleaned.startswith("no"):
        return -1.0, -1.0, True
    values = [float(tok) for tok in _DECIMAL_PATTERN.findall(cleaned)]
    if len(values) >= 2:
        t0 = max(0.0, min(2.56, values[0]))
        t1 = max(0.0, min(2.56, values[1]))
        if t0 > t1:
            t0, t1 = t1, t0
        if (t1 - t0) < 0.01:
            return -1.0, -1.0, False
        return t0, t1, True
    return -1.0, -1.0, False


def score_binary_predictions(y_true: np.ndarray, raw_scores: np.ndarray, metric_names: Sequence[str]) -> Dict[str, float]:
    gt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    score = np.where(np.asarray(raw_scores, dtype=np.float64).reshape(-1) < 0, 0.0, raw_scores)
    pred = (score >= 0.5).astype(np.int64)
    both_classes = len(np.unique(gt)) > 1

    out: Dict[str, float] = {}
    for name in metric_names:
        if name == "accuracy":
            out[name] = float(skm.accuracy_score(gt, pred))
        elif name == "balanced_accuracy":
            out[name] = float(skm.balanced_accuracy_score(gt, pred)) if both_classes else float(skm.accuracy_score(gt, pred))
        elif name == "roc_auc":
            out[name] = float(skm.roc_auc_score(gt, score)) if both_classes else 0.0
        elif name == "pr_auc":
            out[name] = float(skm.average_precision_score(gt, score)) if both_classes else 0.0
        elif name == "f1":
            out[name] = float(skm.f1_score(gt, pred, zero_division=0))
        elif name == "f1_macro":
            out[name] = float(skm.f1_score(gt, pred, average="macro", zero_division=0))
    return out


def score_multiclass_predictions(y_true: np.ndarray, y_onehot: np.ndarray, metric_names: Sequence[str]) -> Dict[str, float]:
    gt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pred = np.argmax(np.asarray(y_onehot), axis=-1)
    multi = len(np.unique(gt)) > 1

    out: Dict[str, float] = {}
    for name in metric_names:
        if name == "accuracy":
            out[name] = float(skm.accuracy_score(gt, pred))
        elif name == "balanced_accuracy":
            out[name] = float(skm.balanced_accuracy_score(gt, pred)) if multi else float(skm.accuracy_score(gt, pred))
        elif name == "cohen_kappa":
            out[name] = float(skm.cohen_kappa_score(gt, pred)) if multi else 0.0
        elif name == "f1_weighted":
            out[name] = float(skm.f1_score(gt, pred, average="weighted", zero_division=0))
        elif name == "f1_macro":
            out[name] = float(skm.f1_score(gt, pred, average="macro", zero_division=0))
    return out


def score_span_predictions(pred_spans: np.ndarray, gt_spans: np.ndarray, parsed_flags: np.ndarray) -> Dict[str, float]:
    """Compute FoG-STAR presence detection and 1D temporal IoU metrics."""
    gt_pos = (gt_spans[:, 0] >= 0.0).astype(np.int64)
    pr_pos = (pred_spans[:, 0] >= 0.0).astype(np.int64)

    count = len(gt_spans)
    acc = float(skm.accuracy_score(gt_pos, pr_pos)) if count > 0 else 0.0
    bacc = float(skm.balanced_accuracy_score(gt_pos, pr_pos)) if len(np.unique(gt_pos)) > 1 else acc
    f1_mac = float(skm.f1_score(gt_pos, pr_pos, average="macro", zero_division=0)) if count > 0 else 0.0

    all_tious = np.zeros((count,), dtype=np.float64)
    pos_tious: List[float] = []
    tp_boundary_errs: List[float] = []

    for i in range(count):
        if not gt_pos[i]:
            all_tious[i] = 1.0 if (not pr_pos[i]) else 0.0
        else:
            if not pr_pos[i]:
                tiou = 0.0
            else:
                gs, ge = float(gt_spans[i, 0]), float(gt_spans[i, 1])
                ps, pe = float(pred_spans[i, 0]), float(pred_spans[i, 1])
                inter = max(0.0, min(ge, pe) - max(gs, ps))
                union = max(1e-6, max(ge, pe) - min(gs, ps))
                tiou = inter / union
                tp_boundary_errs.append(0.5 * (abs(ps - gs) + abs(pe - ge)))
            all_tious[i] = tiou
            pos_tious.append(tiou)

    pos_arr = np.asarray(pos_tious, dtype=np.float64) if pos_tious else np.zeros((1,), dtype=np.float64)
    return {
        "all_mean_tiou": float(all_tious.mean()) if count > 0 else 0.0,
        "pos_mean_tiou": float(pos_arr.mean()) if pos_tious else 0.0,
        "tiou_0.5": float((pos_arr >= 0.5).mean()) if pos_tious else 0.0,
        "tiou_0.7": float((pos_arr >= 0.7).mean()) if pos_tious else 0.0,
        "boundary_mae_s": float(np.mean(tp_boundary_errs)) if tp_boundary_errs else float("nan"),
        "balanced_accuracy": bacc,
        "f1_macro": f1_mac,
        "accuracy": acc,
        "valid_parse_rate": float(parsed_flags.mean()) if count > 0 else 0.0,
        "n_pos_gt": int(gt_pos.sum()),
        "n_pos_pred": int(pr_pos.sum()),
    }


def extract_primary_metric(result: Dict[str, float], task_type: str) -> float:
    if task_type == "localization":
        bacc = float(result.get("balanced_accuracy", float("nan")))
        pos_tiou = float(result.get("pos_mean_tiou", float("nan")))
        return 0.5 * (bacc + pos_tiou) if (math.isfinite(bacc) and math.isfinite(pos_tiou)) else float("nan")
    score = float(result.get("balanced_accuracy", result.get("accuracy", float("nan"))))
    return score if math.isfinite(score) else float("nan")


@torch.no_grad()
def evaluate_task_split(
    model,
    task_bundle: dict,
    loader,
    token_decoder,
    device: str,
    amp_scope,
) -> Dict[str, float]:
    """Run autoregressive validation or test decoding on one benchmark task."""
    unwrapped = model.module if hasattr(model, "module") else model
    unwrapped.eval()

    task_type = task_bundle["task_type"]
    predictions, ground_truths, parse_flags = [], [], []

    for batch in loader:
        patches, prompt_ids, labels, channel_ids, patch_indices, valid_mask, joint_mask = batch
        patches = patches.float().to(device, non_blocking=True)
        prompt_ids = prompt_ids.to(device, non_blocking=True)
        channel_ids = channel_ids.to(device, non_blocking=True)
        patch_indices = patch_indices.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)
        joint_mask = joint_mask.to(device, non_blocking=True)

        with amp_scope:
            if task_type == "localization":
                generated = unwrapped.decode_autoregressive(
                    patches, prompt_ids, channel_ids, patch_indices, valid_mask, joint_attn_mask=joint_mask, max_new_tokens=14
                )
                generated = generated[:, prompt_ids.size(1):]
                for row in generated:
                    valid_ids = [tok for tok in row.tolist() if 0 <= tok <= 50256]
                    t0, t1, ok = decode_span_reply(token_decoder(valid_ids))
                    predictions.append([t0, t1])
                    parse_flags.append(1.0 if ok else 0.0)
            else:
                generated = unwrapped.decode_autoregressive(
                    patches, prompt_ids, channel_ids, patch_indices, valid_mask, joint_attn_mask=joint_mask, max_new_tokens=5
                )
                generated = generated[:, 1:]
                for row in generated:
                    valid_ids = [tok for tok in row.tolist() if 0 <= tok <= 50256]
                    cls_id = decode_classification_reply(
                        token_decoder(valid_ids), task_type, task_bundle["option_to_class_id"]
                    )
                    if task_type == "multiclass":
                        vec = np.zeros(task_bundle["num_classes"], dtype=np.float32)
                        vec[max(0, min(cls_id, task_bundle["num_classes"] - 1))] = 1.0
                        predictions.append(vec)
                    else:
                        predictions.append(cls_id)
        ground_truths.append(labels)

    unwrapped.train()
    gt_array = torch.cat(ground_truths, dim=0).numpy()
    if task_type == "localization":
        return score_span_predictions(
            np.asarray(predictions, dtype=np.float32), gt_array, np.asarray(parse_flags, dtype=np.float32)
        )
    if task_type == "binary":
        return score_binary_predictions(gt_array, np.asarray(predictions, dtype=np.float64), task_bundle["eval_metrics"])
    return score_multiclass_predictions(gt_array, np.asarray(predictions, dtype=np.float32), task_bundle["eval_metrics"])
