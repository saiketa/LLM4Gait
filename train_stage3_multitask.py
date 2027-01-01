"""
Stage 3 (LLM4Gait): SASC-Sampling Multi-Task Instruction Tuning across the 8 Downstream Tasks:
  1. ltmm_daily      (Walking Detection, binary)
  2. gstride         (Frailty Assessment, 3-class)
  3. clinical_gait   (Clinical Gait Diagnosis, 8-class)
  4. duo_gait        (Physical Fatigue Detection, binary)
  5. sisfall         (Acute Fall Detection, binary)
  6. mjff_levodopa   (Motor Symptom Detection, binary)
  7. camargo         (Locomotion Mode Classification, 4-class)
  8. fog_star        (Freezing of Gait Temporal Localization, plain-text spans)

Strictly performs direct reading of pre-split train/val/test .npz files, physical-unit
normalization, SASC-Sampling multi-task training, validation-only model selection (`best_val.pt`),
and a single final test evaluation after training completes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import tiktoken
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from configs.tasks import BASE_TEXT_VOCAB, MAX_SENSOR_TOKENS, PATCH_SAMPLES, STEM_STRIDE
from data.instruction_corpus import load_benchmark_datasets
from data.pretrain_corpus import BinaryTextStream
from models.language_backbone import BackboneConfig
from models.sensor_backbone import SensorTransformer, SensorTransformerConfig
from models.llm4gait_model import LLM4GaitModel
from utils.evaluation import evaluate_task_split, extract_primary_metric
from utils.runtime import (
    build_cosine_lr_schedule,
    load_weights_payload,
    plan_sasc_epoch_budgets,
    save_checkpoint_atomic,
    setup_execution,
    teardown_execution,
    to_json_safe,
)


def instantiate_multitask_model(args, exec_ctx, latest_ckpt: str):
    """Instantiate LLM4GaitModel from resume checkpoint, Stage-2 pretrained checkpoint, or GPT-2."""
    lm_cfg_dict = dict(
        num_layers=12,
        num_heads=12,
        hidden_dim=768,
        max_context_len=args.max_context_len,
        use_bias=False,
        text_vocab_size=50257,
        dropout_rate=0.1,
    )

    if os.path.exists(latest_ckpt):
        load_kind, source_path = "resume", latest_ckpt
    elif args.stage2_ckpt and os.path.exists(args.stage2_ckpt):
        load_kind, source_path = "pretrained", args.stage2_ckpt
    else:
        load_kind, source_path = "gpt2", None

    resumed_payload = None
    if source_path is not None:
        payload = load_weights_payload(source_path)
        weights = {k.removeprefix("_orig_mod."): v for k, v in payload["model"].items()}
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
            patch_samples=enc_cfg_dict.get("patch_samples", args.patch_samples),
            stem_stride=enc_cfg_dict.get("stem_stride", args.stem_stride),
            unfreeze_top_blocks=args.unfreeze_top_blocks,
        )
        if enc_cfg_dict:
            model.enc_cfg_dict.update(enc_cfg_dict)
            model.sensor_encoder = SensorTransformer(SensorTransformerConfig(**model.enc_cfg_dict))
        model.load_checkpoint_weights(weights)
        model.configure_encoder_unfreezing(args.unfreeze_top_blocks)
        global_step = payload["global_step"] if load_kind == "resume" else 0
        start_epoch = payload["epoch"] + 1 if load_kind == "resume" else 0
        resumed_payload = payload if load_kind == "resume" else None
    else:
        tok_path = args.tokenizer_ckpt if (args.tokenizer_ckpt and os.path.exists(args.tokenizer_ckpt)) else None
        model = LLM4GaitModel(
            BackboneConfig(**lm_cfg_dict),
            tokenizer_ckpt=tok_path,
            init_mode="gpt2",
            patch_samples=args.patch_samples,
            stem_stride=args.stem_stride,
            local_gpt2_root=args.local_gpt2_root,
            unfreeze_top_blocks=args.unfreeze_top_blocks,
        )
        for k in ("num_layers", "num_heads", "hidden_dim", "max_context_len", "use_bias", "text_vocab_size"):
            lm_cfg_dict[k] = getattr(model.lm_backbone.cfg, k)
        global_step, start_epoch = 0, 0

    model.to(exec_ctx.device)
    return model, lm_cfg_dict, global_step, start_epoch, load_kind, resumed_payload


def main(args):
    exec_ctx = setup_execution(args.seed)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints", f"multitask-{args.scale}")
    if exec_ctx.is_main_rank:
        os.makedirs(ckpt_dir, exist_ok=True)
        print(
            f"[Stage 3 Multi-Task] device={exec_ctx.device} dtype={exec_ctx.amp_dtype} epochs={args.epochs} "
            f"channel_mode={args.channel_mode} sasc={args.use_sasc}",
            flush=True,
        )

    text_stream = None
    if args.text_dir and args.text_lm_weight > 0.0:
        train_bin = os.path.join(args.text_dir, "train.bin")
        if os.path.isfile(train_bin):
            text_stream = BinaryTextStream(
                train_bin,
                seq_len=args.text_seq_len,
                batch_size=args.text_batch_size,
                device=exec_ctx.device,
                device_kind=exec_ctx.device_kind,
            )

    requested = [s.strip() for s in args.tasks.split(",") if s.strip()] if args.tasks else None
    task_bundles = load_benchmark_datasets(
        args.benchmark_dir,
        splits=("train", "val", "test"),
        requested_tasks=requested,
        patch_samples=args.patch_samples,
        max_sensor_tokens=args.max_sensor_tokens,
        max_text_tokens=args.max_text_tokens,
        channel_mode=args.channel_mode,
        shard_cache_size=args.shard_cache_size,
    )

    eval_workers = min(2, args.num_workers)
    train_sets = []
    for bundle in task_bundles:
        train_sets.append(bundle["dataset_train"])
        bundle["val_loader"] = DataLoader(
            bundle["dataset_val"],
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=eval_workers,
            pin_memory=(exec_ctx.device_kind == "cuda"),
        )
        bundle["test_loader"] = DataLoader(
            bundle["dataset_test"],
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=eval_workers,
            pin_memory=(exec_ctx.device_kind == "cuda"),
        )

    combined_train = ConcatDataset(train_sets)
    task_ids = [b["task_id"] for b in task_bundles]
    task_sizes = [len(ds) for ds in train_sets]
    subject_counts, subject_weight_arrays = [], []
    for ds in train_sets:
        n_subj, w_arr = ds.subject_balance_profile()
        subject_counts.append(n_subj)
        subject_weight_arrays.append(w_arr)

    pass_caps, backload_gamma, base_epoch_draws = plan_sasc_epoch_budgets(
        task_ids=task_ids,
        task_sizes=task_sizes,
        task_subject_counts=subject_counts,
        num_epochs=args.epochs,
        min_passes=args.sasc_min_passes,
        subject_ref=args.sasc_subject_ref,
        window_ref=args.sasc_window_ref,
        ramp_exponent=args.sasc_ramp_exponent,
    )

    if exec_ctx.is_main_rank:
        print("[Stage 3 SASC] Per-task budgets:", flush=True)
        for tid, n_win, n_subj in zip(task_ids, task_sizes, subject_counts):
            ep0_rate = base_epoch_draws[tid][0] / max(1, n_win)
            eplast_rate = base_epoch_draws[tid][-1] / max(1, n_win)
            print(
                f"  {tid:32s} | N={n_win:6d} | S={n_subj:4d} | P_max={pass_caps[tid]:4.2f} "
                f"| gamma={backload_gamma[tid]:.2f} | ep0={ep0_rate:.2f}x -> ep{args.epochs - 1}={eplast_rate:.2f}x",
                flush=True,
            )

    task_multipliers = {tid: 1.0 for tid in task_ids}
    peak_val_by_task = {tid: float("-inf") for tid in task_ids}
    consumed_passes = {tid: 0.0 for tid in task_ids}

    def make_epoch_train_loader(ep_idx: int):
        ep_clamped = min(ep_idx, args.epochs - 1)
        planned_draws = []
        for tid, n_win in zip(task_ids, task_sizes):
            if args.use_sasc:
                desired = base_epoch_draws[tid][ep_clamped] * task_multipliers[tid]
                remaining = max(0.0, pass_caps[tid] - consumed_passes[tid])
                floor_draws = args.sasc_replay_floor * float(n_win)
                upper_draws = max(floor_draws, min(args.max_oversample_ratio * float(n_win), (remaining + 0.15) * float(n_win)))
                planned_draws.append(min(desired, upper_draws))
            else:
                planned_draws.append(float(n_win))

        epoch_samples = max(args.sensor_batch_size, int(round(sum(planned_draws))))
        draw_sum = max(1e-8, sum(planned_draws))
        per_sample_weights = []
        sampling_report = {}

        for tid, n_win, draws, sw_vec in zip(task_ids, task_sizes, planned_draws, subject_weight_arrays):
            expected = (draws / draw_sum) * epoch_samples
            unit_w = expected / max(1, n_win)
            per_sample_weights.extend((sw_vec * unit_w).tolist())
            ep_pass = float(expected / max(1, n_win))
            sampling_report[tid] = {
                "multiplier": round(float(task_multipliers[tid]), 4),
                "share_pct": round(100.0 * draws / draw_sum, 2),
                "epoch_passes": round(ep_pass, 3),
                "cum_passes": round(float(consumed_passes[tid] + ep_pass), 3),
                "pass_cap": round(float(pass_caps[tid]), 2),
            }

        rng = torch.Generator().manual_seed(args.seed + ep_idx * 9973)
        sampler = WeightedRandomSampler(
            torch.tensor(per_sample_weights, dtype=torch.double),
            num_samples=epoch_samples,
            replacement=True,
            generator=rng,
        )
        loader = DataLoader(
            combined_train,
            sampler=sampler,
            batch_size=args.sensor_batch_size,
            num_workers=args.num_workers,
            pin_memory=(exec_ctx.device_kind == "cuda"),
            drop_last=True,
        )
        return loader, sampling_report

    latest_ckpt = os.path.join(ckpt_dir, "latest.pt")
    best_val_ckpt = os.path.join(ckpt_dir, "best_val.pt")
    summary_json = os.path.join(ckpt_dir, "metrics.json")

    model, lm_cfg_dict, global_step, start_epoch, load_kind, resumed_payload = instantiate_multitask_model(
        args, exec_ctx, latest_ckpt
    )
    if resumed_payload is not None:
        task_multipliers.update(resumed_payload.get("task_multipliers", {}))
        peak_val_by_task.update(resumed_payload.get("peak_val_by_task", {}))
        consumed_passes.update(resumed_payload.get("consumed_passes", {}))

    grad_scaler = torch.amp.GradScaler(exec_ctx.device_kind, enabled=(exec_ctx.amp_dtype == "float16"))
    optimizer = model.build_adamw_optimizer(args.weight_decay, args.learning_rate, (args.beta1, args.beta2), exec_ctx.device_kind)
    if resumed_payload is not None and "optimizer" in resumed_payload:
        optimizer.load_state_dict(resumed_payload["optimizer"])
    resumed_payload = None

    if exec_ctx.distributed:
        model = DDP(model, device_ids=[exec_ctx.local_rank])
    unwrapped_model = model.module if exec_ctx.distributed else model
    vocab_offset = unwrapped_model.lm_backbone.cfg.text_vocab_size

    total_draws = sum(sum(v) for v in base_epoch_draws.values()) if args.use_sasc else sum(task_sizes) * args.epochs
    total_steps = max(1, int(round(total_draws)) // args.sensor_batch_size)
    lr_table = build_cosine_lr_schedule(
        args.learning_rate,
        args.min_lr,
        num_epochs=1,
        steps_per_epoch=total_steps,
        warmup_epochs=0,
        warmup_steps=int(args.warmup_ratio * total_steps),
    )

    bpe = tiktoken.get_encoding("gpt2")
    metrics_log = {"history": [], "best_val": None, "final_test": None}
    best_val_score = float("-inf")
    if load_kind == "resume" and os.path.isfile(summary_json):
        with open(summary_json, "r") as f:
            metrics_log = json.load(f)
        if metrics_log.get("best_val"):
            best_val_score = float(metrics_log["best_val"]["score"])

    for epoch in range(start_epoch, args.epochs):
        t_ep = time.time()
        train_loader, sampling_report = make_epoch_train_loader(epoch)
        steps_this_epoch = max(1, len(train_loader))

        if exec_ctx.is_main_rank:
            summary_str = ", ".join(
                f"{k.split('/')[0]}={v['share_pct']:.1f}%({v['epoch_passes']:.2f}x)"
                for k, v in sampling_report.items()
            )
            print(f"[Stage3] epoch {epoch}/{args.epochs - 1} sampling: {summary_str}", flush=True)

        t_window, logged_steps = time.time(), 0
        for step_idx, batch in enumerate(train_loader):
            cur_lr = lr_table[min(global_step, len(lr_table) - 1)] if args.use_lr_decay else args.learning_rate
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            patches, text_ids, text_targets, channel_ids, patch_indices, valid_mask, joint_mask = batch
            patches = patches.float().to(exec_ctx.device, non_blocking=True)
            text_ids = text_ids.to(exec_ctx.device, non_blocking=True)
            text_targets = text_targets.to(exec_ctx.device, non_blocking=True)
            channel_ids = channel_ids.to(exec_ctx.device, non_blocking=True)
            patch_indices = patch_indices.to(exec_ctx.device, non_blocking=True)
            valid_mask = valid_mask.to(exec_ctx.device, non_blocking=True)
            joint_mask = joint_mask.to(exec_ctx.device, non_blocking=True)

            ignore_sensor = torch.full(
                (patches.size(0), patches.size(1)),
                fill_value=-1 - vocab_offset,
                dtype=torch.long,
                device=exec_ctx.device,
            )
            if exec_ctx.distributed:
                model.require_backward_grad_sync = (step_idx + 1) % args.grad_accum_steps == 0

            with exec_ctx.amp_scope:
                loss_qa, stats_qa, _ = model(
                    patches=patches,
                    sensor_targets=ignore_sensor,
                    text_ids=text_ids,
                    text_targets=text_targets,
                    channel_ids=channel_ids,
                    patch_indices=patch_indices,
                    valid_mask=valid_mask,
                    joint_attn_mask=joint_mask,
                )
                if text_stream is not None:
                    t_in, t_tgt = text_stream.next_batch(with_targets=True)
                    loss_lm, _, _ = model(text_ids=t_in, text_targets=t_tgt)
                    total_loss = (loss_qa + args.text_lm_weight * loss_lm) / args.grad_accum_steps
                else:
                    total_loss = loss_qa / args.grad_accum_steps

            grad_scaler.scale(total_loss).backward()
            if (step_idx + 1) % args.grad_accum_steps == 0:
                if args.max_grad_norm > 0.0:
                    grad_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                grad_scaler.step(optimizer)
                grad_scaler.update()
                optimizer.zero_grad(set_to_none=True)

            logged_steps += 1
            if (global_step + 1) % args.log_every == 0 and exec_ctx.is_main_rank:
                ms_step = (max(1e-6, time.time() - t_window) / logged_steps) * 1000.0
                print(
                    f"[Stage3] ep {epoch}/{args.epochs - 1} step [{step_idx + 1}/{steps_this_epoch}]: "
                    f"loss {stats_qa['train/loss']:.4f}, acc {100 * stats_qa['train/accuracy']:.1f}%, "
                    f"lr {cur_lr:.2e}, {ms_step:.0f} ms/step",
                    flush=True,
                )
                t_window, logged_steps = time.time(), 0
            global_step += 1

        # Validation-only evaluation at end of epoch (strictly validation-driven model selection)
        if exec_ctx.is_main_rank:
            val_results, val_scores, cls_val_baccs = {}, [], []
            loc_val_tiou = float("nan")

            for bundle in task_bundles:
                tid = bundle["task_id"]
                ttype = bundle["task_type"]
                v_res = evaluate_task_split(
                    unwrapped_model, bundle, bundle["val_loader"], bpe.decode, exec_ctx.device, exec_ctx.amp_scope
                )
                val_results[tid] = v_res

                if ttype in ("binary", "multiclass") and "balanced_accuracy" in v_res:
                    cls_val_baccs.append(float(v_res["balanced_accuracy"]))
                elif ttype == "localization":
                    loc_val_tiou = float(v_res.get("all_mean_tiou", float("nan")))

                v_score = extract_primary_metric(v_res, ttype)
                if math.isfinite(v_score):
                    val_scores.append(v_score)
                    consumed_passes[tid] += float(sampling_report.get(tid, {}).get("epoch_passes", 0.0))
                    if args.use_sasc:
                        rem_frac = max(0.05, (pass_caps[tid] - consumed_passes[tid]) / max(1e-6, pass_caps[tid]))
                        if v_score < peak_val_by_task[tid] - 0.005:
                            next_m = task_multipliers[tid] * args.val_drop_decay
                        elif (
                            peak_val_by_task[tid] > float("-inf")
                            and v_score <= peak_val_by_task[tid] + 0.002
                            and consumed_passes[tid] >= 0.75 * pass_caps[tid]
                        ):
                            next_m = task_multipliers[tid] * 0.80
                        else:
                            peak_val_by_task[tid] = max(peak_val_by_task[tid], v_score)
                            next_m = task_multipliers[tid] * math.exp(
                                args.sasc_eta * (1.0 - min(1.0, max(0.0, v_score))) * rem_frac
                            )
                        task_multipliers[tid] = min(args.max_task_mult, max(args.sasc_replay_floor, next_m))
                print(f"  [{tid}] val={to_json_safe(v_res)}", flush=True)

            mean_val = float(np.mean(val_scores)) if val_scores else float("nan")
            mean_cls_val = float(np.mean(cls_val_baccs)) if cls_val_baccs else float("nan")
            elapsed = time.time() - t_ep
            print(
                f"=== Epoch {epoch} VAL SUMMARY: mean_val={mean_val:.4f} "
                f"| 7-Cls_Val_BAcc={mean_cls_val:.4f} | FoG-STAR_val_all_tIoU={loc_val_tiou:.4f} "
                f"| elapsed={elapsed / 60.0:.1f} min ===",
                flush=True,
            )

            payload = {
                "model": unwrapped_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lm_cfg_dict": lm_cfg_dict,
                "enc_cfg_dict": unwrapped_model.enc_cfg_dict,
                "channel_mode": args.channel_mode,
                "global_step": global_step,
                "epoch": epoch,
                "task_multipliers": dict(task_multipliers),
                "peak_val_by_task": dict(peak_val_by_task),
                "consumed_passes": dict(consumed_passes),
            }
            save_checkpoint_atomic(payload, latest_ckpt)
            save_checkpoint_atomic(payload, os.path.join(ckpt_dir, f"epoch-{epoch}.pt"))

            metrics_log["history"].append(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "mean_val": mean_val,
                    "mean_7cls_val_bacc": mean_cls_val,
                    "fog_star_val_all_tiou": loc_val_tiou,
                    "elapsed_sec": round(elapsed, 1),
                    "sampling": sampling_report,
                    "val": to_json_safe(val_results),
                }
            )
            if math.isfinite(mean_val) and mean_val > best_val_score:
                best_val_score = mean_val
                metrics_log["best_val"] = {
                    "epoch": epoch,
                    "score": mean_val,
                    "mean_7cls_val_bacc": mean_cls_val,
                    "fog_star_val_all_tiou": loc_val_tiou,
                }
                save_checkpoint_atomic(payload, best_val_ckpt)

            tmp_json = summary_json + ".tmp"
            with open(tmp_json, "w") as f:
                json.dump(to_json_safe(metrics_log), f, indent=2)
            os.replace(tmp_json, summary_json)

    # Single final test evaluation after training finishes, using best validation checkpoint
    if exec_ctx.is_main_rank:
        selected_ckpt = best_val_ckpt if os.path.isfile(best_val_ckpt) else latest_ckpt
        if os.path.isfile(selected_ckpt):
            best_payload = torch.load(selected_ckpt, map_location="cpu", weights_only=False)
            unwrapped_model.load_checkpoint_weights(best_payload["model"])
            selected_epoch = best_payload.get("epoch", args.epochs - 1)
        else:
            selected_epoch = args.epochs - 1

        test_results, test_scores, cls_test_baccs = {}, [], []
        loc_test_tiou = float("nan")
        print(f"\n[Stage3] Final Test Evaluation using {os.path.basename(selected_ckpt)} (epoch {selected_epoch}):", flush=True)
        for bundle in task_bundles:
            tid = bundle["task_id"]
            ttype = bundle["task_type"]
            t_res = evaluate_task_split(
                unwrapped_model, bundle, bundle["test_loader"], bpe.decode, exec_ctx.device, exec_ctx.amp_scope
            )
            test_results[tid] = t_res
            if ttype in ("binary", "multiclass") and "balanced_accuracy" in t_res:
                cls_test_baccs.append(float(t_res["balanced_accuracy"]))
            elif ttype == "localization":
                loc_test_tiou = float(t_res.get("all_mean_tiou", float("nan")))
            t_score = extract_primary_metric(t_res, ttype)
            if math.isfinite(t_score):
                test_scores.append(t_score)
            print(f"  [TEST {tid}] {to_json_safe(t_res)}", flush=True)

        mean_test = float(np.mean(test_scores)) if test_scores else float("nan")
        mean_cls_test = float(np.mean(cls_test_baccs)) if cls_test_baccs else float("nan")
        print(
            f"=== FINAL TEST SUMMARY (epoch {selected_epoch}): mean_test={mean_test:.4f} "
            f"| 7-Cls_Test_BAcc={mean_cls_test:.4f} | FoG-STAR_test_all_tIoU={loc_test_tiou:.4f} ===",
            flush=True,
        )
        metrics_log["final_test"] = {
            "selected_epoch": selected_epoch,
            "checkpoint": os.path.basename(selected_ckpt),
            "mean_test": mean_test,
            "mean_7cls_test_bacc": mean_cls_test,
            "fog_star_test_all_tiou": loc_test_tiou,
            "tasks": to_json_safe(test_results),
        }
        tmp_json = summary_json + ".tmp"
        with open(tmp_json, "w") as f:
            json.dump(to_json_safe(metrics_log), f, indent=2)
        os.replace(tmp_json, summary_json)

    teardown_execution(exec_ctx)


def parse_args():
    p = argparse.ArgumentParser("LLM4Gait Stage-3 SASC-Sampling 8-Task Instruction Tuning")
    p.add_argument("--benchmark_dir", type=str, required=True, help="Root directory containing pre-split task folders")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory for Stage-3 checkpoints & metrics")
    p.add_argument("--stage2_ckpt", type=str, default="", help="Path to Stage-2 pretrained checkpoint (e.g. best.pt)")
    p.add_argument("--tokenizer_ckpt", type=str, default="", help="Fallback Stage-1 tokenizer checkpoint")
    p.add_argument("--text_dir", type=str, default="", help="Optional directory containing GPT-2 BPE train.bin")
    p.add_argument("--local_gpt2_root", type=str, default="", help="Optional local cache folder for GPT-2 weights")
    p.add_argument("--tasks", type=str, default="", help="Comma-separated subset of the 8 tasks (empty = all 8)")
    p.add_argument("--scale", default="B", choices=["B", "L", "XL"])
    p.add_argument("--channel_mode", default="none", choices=["none", "axis_only"])
    p.add_argument("--patch_samples", default=PATCH_SAMPLES, type=int)
    p.add_argument("--stem_stride", default=STEM_STRIDE, type=int)
    p.add_argument("--max_sensor_tokens", default=MAX_SENSOR_TOKENS, type=int)
    p.add_argument("--max_text_tokens", default=160, type=int)
    p.add_argument("--max_context_len", default=1024, type=int)
    p.add_argument("--text_seq_len", default=256, type=int)
    p.add_argument("--sensor_batch_size", default=64, type=int)
    p.add_argument("--eval_batch_size", default=64, type=int)
    p.add_argument("--text_batch_size", default=4, type=int)
    p.add_argument("--grad_accum_steps", default=2, type=int)
    p.add_argument("--epochs", default=8, type=int)
    p.add_argument("--learning_rate", default=5e-4, type=float)
    p.add_argument("--min_lr", default=5e-5, type=float)
    p.add_argument("--warmup_ratio", default=0.05, type=float)
    p.add_argument("--use_lr_decay", default=True, action="store_true")
    p.add_argument("--weight_decay", default=0.1, type=float)
    p.add_argument("--beta1", default=0.9, type=float)
    p.add_argument("--beta2", default=0.95, type=float)
    p.add_argument("--max_grad_norm", default=1.0, type=float)
    p.add_argument("--text_lm_weight", default=0.1, type=float)
    p.add_argument("--unfreeze_top_blocks", default=2, type=int)
    p.add_argument("--use_sasc", default=True, action="store_true")
    p.add_argument("--no_sasc", dest="use_sasc", action="store_false")
    p.add_argument("--sasc_eta", default=0.6, type=float)
    p.add_argument("--val_drop_decay", default=0.65, type=float)
    p.add_argument("--max_task_mult", default=2.0, type=float)
    p.add_argument("--max_oversample_ratio", default=2.0, type=float)
    p.add_argument("--sasc_min_passes", default=1.8, type=float)
    p.add_argument("--sasc_subject_ref", default=50.0, type=float)
    p.add_argument("--sasc_window_ref", default=50000.0, type=float)
    p.add_argument("--sasc_ramp_exponent", default=1.5, type=float)
    p.add_argument("--sasc_replay_floor", default=0.08, type=float)
    p.add_argument("--shard_cache_size", default=4, type=int)
    p.add_argument("--num_workers", default=2, type=int)
    p.add_argument("--log_every", default=100, type=int)
    p.add_argument("--seed", default=1337, type=int)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
