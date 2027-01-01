"""
Standalone Validation / Test Evaluation Script for LLM4Gait across all 8 Downstream Tasks:
  1. ltmm_daily      (Walking Detection, binary)
  2. gstride         (Frailty Assessment, 3-class)
  3. clinical_gait   (Clinical Gait Diagnosis, 8-class)
  4. duo_gait        (Physical Fatigue Detection, binary)
  5. sisfall         (Acute Fall Detection, binary)
  6. mjff_levodopa   (Motor Symptom Detection, binary)
  7. camargo         (Locomotion Mode Classification, 4-class)
  8. fog_star        (Freezing of Gait Temporal Localization, plain-text spans)
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import tiktoken
import torch
from torch.utils.data import DataLoader

from configs.tasks import BASE_TEXT_VOCAB, MAX_SENSOR_TOKENS, PATCH_SAMPLES, STEM_STRIDE
from data.instruction_corpus import load_benchmark_datasets
from models.language_backbone import BackboneConfig
from models.sensor_backbone import SensorTransformer, SensorTransformerConfig
from models.llm4gait_model import LLM4GaitModel
from utils.evaluation import evaluate_task_split, extract_primary_metric
from utils.runtime import load_weights_payload, setup_execution, teardown_execution, to_json_safe


def load_trained_model(ckpt_path: str, device: str, patch_samples: int, stem_stride: int) -> tuple[LLM4GaitModel, str]:
    payload = load_weights_payload(ckpt_path)
    weights = {k.removeprefix("_orig_mod."): v for k, v in payload["model"].items()}
    lm_cfg_dict = dict(
        num_layers=12,
        num_heads=12,
        hidden_dim=768,
        max_context_len=1024,
        use_bias=False,
        text_vocab_size=50257,
        dropout_rate=0.0,
    )
    if "lm_cfg_dict" in payload:
        for k in ("num_layers", "num_heads", "hidden_dim", "max_context_len", "use_bias", "text_vocab_size"):
            if k in payload["lm_cfg_dict"]:
                lm_cfg_dict[k] = payload["lm_cfg_dict"][k]
    else:
        lm_cfg_dict["use_bias"] = "lm_backbone.final_norm.bias" in weights
        if "lm_backbone.token_embed.weight" in weights:
            lm_cfg_dict["text_vocab_size"] = int(weights["lm_backbone.token_embed.weight"].shape[0])
            lm_cfg_dict["hidden_dim"] = int(weights["lm_backbone.token_embed.weight"].shape[1])
        if "lm_backbone.pos_embed.weight" in weights:
            lm_cfg_dict["max_context_len"] = int(weights["lm_backbone.pos_embed.weight"].shape[0])
        inferred_layers = sum(
            1 for k in weights if k.startswith("lm_backbone.layers.") and k.endswith(".attn_norm.weight")
        )
        if inferred_layers > 0:
            lm_cfg_dict["num_layers"] = inferred_layers

    enc_cfg_dict = dict(payload.get("enc_cfg_dict", {}))
    codebook_size = (
        int(weights["lm_backbone.output_head.weight"].shape[0]) - BASE_TEXT_VOCAB
        if "lm_backbone.output_head.weight" in weights
        else 1024
    )

    model = LLM4GaitModel(
        BackboneConfig(**lm_cfg_dict),
        init_mode="scratch",
        sensor_hidden_dim=enc_cfg_dict.get("hidden_dim", 768),
        sensor_codebook_size=codebook_size,
        patch_samples=enc_cfg_dict.get("patch_samples", patch_samples),
        stem_stride=enc_cfg_dict.get("stem_stride", stem_stride),
    )
    if enc_cfg_dict:
        model.enc_cfg_dict.update(enc_cfg_dict)
        model.sensor_encoder = SensorTransformer(SensorTransformerConfig(**model.enc_cfg_dict))
    model.load_checkpoint_weights(weights)
    model.to(device)
    model.eval()
    return model, payload.get("channel_mode", "none")


def main(args):
    exec_ctx = setup_execution(args.seed)
    model, saved_channel_mode = load_trained_model(args.ckpt_path, exec_ctx.device, args.patch_samples, args.stem_stride)
    channel_mode = args.channel_mode or saved_channel_mode

    requested = [s.strip() for s in args.tasks.split(",") if s.strip()] if args.tasks else None
    task_bundles = load_benchmark_datasets(
        args.benchmark_dir,
        splits=(args.split,),
        requested_tasks=requested,
        patch_samples=args.patch_samples,
        max_sensor_tokens=args.max_sensor_tokens,
        max_text_tokens=args.max_text_tokens,
        channel_mode=channel_mode,
        shard_cache_size=args.shard_cache_size,
    )

    bpe = tiktoken.get_encoding("gpt2")
    per_task_metrics = {}
    scores, cls_baccs = [], []
    loc_tiou = float("nan")

    print(f"[LLM4Gait Eval] ckpt={args.ckpt_path} | split={args.split} | channel_mode={channel_mode}", flush=True)
    for bundle in task_bundles:
        tid = bundle["task_id"]
        ds = bundle[f"dataset_{args.split}"]
        loader = DataLoader(
            ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(exec_ctx.device_kind == "cuda"),
        )
        res = evaluate_task_split(model, bundle, loader, bpe.decode, exec_ctx.device, exec_ctx.amp_scope)
        per_task_metrics[tid] = res
        primary = extract_primary_metric(res, bundle["task_type"])
        if math.isfinite(primary):
            scores.append(primary)
        if bundle["task_type"] in ("binary", "multiclass") and "balanced_accuracy" in res:
            cls_baccs.append(float(res["balanced_accuracy"]))
        elif bundle["task_type"] == "localization":
            loc_tiou = float(res.get("all_mean_tiou", float("nan")))
        print(f"  [{tid:32s}] (n={len(ds):5d}) {to_json_safe(res)}", flush=True)

    report = {
        "ckpt_path": args.ckpt_path,
        "split": args.split,
        "mean_primary_score": float(np.mean(scores)) if scores else float("nan"),
        "mean_7cls_bacc": float(np.mean(cls_baccs)) if cls_baccs else float("nan"),
        "fog_star_all_tiou": loc_tiou,
        "tasks": per_task_metrics,
    }
    print(
        f"=== {args.split.upper()} SUMMARY: mean_primary={report['mean_primary_score']:.4f} "
        f"| 7-Cls_BAcc={report['mean_7cls_bacc']:.4f} | FoG-STAR_all_tIoU={loc_tiou:.4f} ===",
        flush=True,
    )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(to_json_safe(report), f, indent=2)
        print(f"Saved evaluation results to {args.out_json}", flush=True)

    teardown_execution(exec_ctx)


def parse_args():
    p = argparse.ArgumentParser("LLM4Gait Standalone 8-Task Evaluation")
    p.add_argument("--ckpt_path", type=str, required=True, help="Path to Stage-3 weights (.safetensors or .pt)")
    p.add_argument("--benchmark_dir", type=str, required=True, help="Root directory containing pre-split task folders")
    p.add_argument("--split", type=str, default="test", choices=["val", "test"])
    p.add_argument("--tasks", type=str, default="", help="Comma-separated subset of the 8 tasks (empty = all 8)")
    p.add_argument("--out_json", type=str, default="", help="Optional output JSON path")
    p.add_argument("--channel_mode", type=str, default="", choices=["", "none", "axis_only"])
    p.add_argument("--patch_samples", default=PATCH_SAMPLES, type=int)
    p.add_argument("--stem_stride", default=STEM_STRIDE, type=int)
    p.add_argument("--max_sensor_tokens", default=MAX_SENSOR_TOKENS, type=int)
    p.add_argument("--max_text_tokens", default=160, type=int)
    p.add_argument("--eval_batch_size", default=64, type=int)
    p.add_argument("--shard_cache_size", default=4, type=int)
    p.add_argument("--num_workers", default=2, type=int)
    p.add_argument("--seed", default=1337, type=int)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
