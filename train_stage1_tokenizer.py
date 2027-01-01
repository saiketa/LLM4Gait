"""
Stage 1 (LLM4Gait): Text-Aligned Amplitude-Shape Disentangled RVQ Tokenizer.

Direct-read training & validation over pre-split `.npz` IMU directories (`--train_dir`, `--val_dir`)
and GPT-2 BPE uint16 text memmap (`--text_dir/train.bin`).
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from configs.tasks import MAX_SENSOR_TOKENS, PATCH_SAMPLES, STEM_STRIDE
from data.pretrain_corpus import BinaryTextStream, GroupedShardSampler, InertialCorpusDataset
from models.gait_tokenizer import TextAlignedGaitTokenizer
from models.sensor_backbone import SensorTransformerConfig
from utils.runtime import (
    ExecutionContext,
    build_cosine_lr_schedule,
    locate_pretrained_lm,
    save_checkpoint_atomic,
    setup_execution,
    teardown_execution,
)


@torch.no_grad()
def validate_tokenizer(
    model,
    loader: DataLoader,
    exec_ctx: ExecutionContext,
    max_batches: int = 0,
) -> dict:
    unwrapped = model.module if hasattr(model, "module") else model
    unwrapped.eval()

    totals, waves, jerks, mags, scales, commits = [], [], [], [], [], []
    vocab_size = unwrapped.autoencoder.rvq.vocab_size
    num_stages = unwrapped.autoencoder.num_stages
    usage_counts = torch.zeros((num_stages, vocab_size), dtype=torch.long)

    for step_idx, batch in enumerate(loader):
        if max_batches > 0 and step_idx >= max_batches:
            break
        patches, channel_ids, patch_indices, valid_mask = batch
        patches = patches.float().to(exec_ctx.device, non_blocking=True)
        channel_ids = channel_ids.to(exec_ctx.device, non_blocking=True)
        patch_indices = patch_indices.to(exec_ctx.device, non_blocking=True)
        valid_mask = valid_mask.to(exec_ctx.device, non_blocking=True)

        with exec_ctx.amp_scope:
            _, _, stats = unwrapped(
                patches, patches, channel_ids=channel_ids, patch_indices=patch_indices, valid_mask=valid_mask, grl_weight=0.0
            )
            enc_mask = valid_mask.unsqueeze(1).repeat(1, patches.size(1), 1).unsqueeze(1)
            _, code_ids, _, _, _ = unwrapped.autoencoder.encode_and_quantize(
                patches, channel_ids=channel_ids, patch_indices=patch_indices, attn_mask=enc_mask, valid_mask=valid_mask
            )
            flat_valid = valid_mask.reshape(-1)
            for k in range(num_stages):
                usage_counts[k] += torch.bincount(code_ids[:, k][flat_valid].cpu(), minlength=vocab_size)

        totals.append(float(stats["val/total_loss"]))
        waves.append(float(stats["val/wave_loss"]))
        jerks.append(float(stats["val/jerk_loss"]))
        mags.append(float(stats["val/mag_loss"]))
        scales.append(float(stats["val/scale_loss"]))
        commits.append(float(stats["val/commit_loss"]))

    unwrapped.train()
    if not totals:
        return {"val/total_loss": float("nan")}

    stage_summary = {}
    for k in range(num_stages):
        probs = usage_counts[k].float() / usage_counts[k].sum().clamp_min(1.0)
        nz = probs[probs > 0]
        ppl = float(torch.exp(-(nz * torch.log(nz)).sum()).item()) if nz.numel() > 0 else 0.0
        used = int((usage_counts[k] > 0).sum().item())
        stage_summary[f"val/used_s{k}"] = used
        stage_summary[f"val/pct_s{k}"] = 100.0 * used / max(1, vocab_size)
        stage_summary[f"val/ppl_s{k}"] = ppl

    return {
        "val/total_loss": float(np.mean(totals)),
        "val/wave_loss": float(np.mean(waves)),
        "val/jerk_loss": float(np.mean(jerks)),
        "val/mag_loss": float(np.mean(mags)),
        "val/scale_loss": float(np.mean(scales)),
        "val/commit_loss": float(np.mean(commits)),
        **stage_summary,
    }


def main(args):
    exec_ctx = setup_execution(args.seed)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints", "tokenizer")
    if exec_ctx.is_main_rank:
        os.makedirs(ckpt_dir, exist_ok=True)
        print(
            f"[Stage 1 Tokenizer] device={exec_ctx.device} dtype={exec_ctx.amp_dtype} "
            f"channel_mode={args.channel_mode} patch={args.patch_samples} stride={args.stem_stride} "
            f"tokens={args.max_sensor_tokens} RVQ={args.num_stages}x{args.codebook_size} "
            f"bs={args.batch_size}x{args.grad_accum_steps}",
            flush=True,
        )

    text_stream = BinaryTextStream(
        os.path.join(args.text_dir, "train.bin"),
        seq_len=args.text_seq_len,
        batch_size=args.text_batch_size,
        device=exec_ctx.device,
        device_kind=exec_ctx.device_kind,
    )

    train_corpus = InertialCorpusDataset(
        args.train_dir,
        patch_samples=args.patch_samples,
        max_tokens=args.max_sensor_tokens,
        channel_mode=args.channel_mode,
        causal_mode=False,
        shard_cache_size=args.shard_cache_size,
    )
    train_sampler = GroupedShardSampler(
        train_corpus.sample_shard_ids,
        shuffle=True,
        shards_per_group=args.shards_per_group,
        seed=args.seed,
        rank=exec_ctx.rank,
        world_size=exec_ctx.world_size,
        corpus_names=train_corpus.corpus_names,
        per_corpus_cap=args.per_corpus_cap,
    )
    train_loader = DataLoader(
        train_corpus,
        sampler=train_sampler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(exec_ctx.device_kind == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
    )

    val_loader = None
    val_corpus = None
    if args.val_dir and os.path.exists(args.val_dir):
        val_corpus = InertialCorpusDataset(
            args.val_dir,
            patch_samples=args.patch_samples,
            max_tokens=args.max_sensor_tokens,
            channel_mode=args.channel_mode,
            causal_mode=False,
            shard_cache_size=1,
        )
        val_sampler = GroupedShardSampler(
            val_corpus.sample_shard_ids,
            shuffle=False,
            shards_per_group=2,
            seed=args.seed,
            rank=exec_ctx.rank,
            world_size=exec_ctx.world_size,
        )
        val_loader = DataLoader(
            val_corpus,
            sampler=val_sampler,
            batch_size=args.batch_size,
            num_workers=0,
            pin_memory=(exec_ctx.device_kind == "cuda"),
            drop_last=False,
        )

    enc_cfg_dict = dict(
        num_layers=12,
        num_heads=12,
        hidden_dim=768,
        max_seq_len=max(args.max_context_len, args.max_sensor_tokens),
        patch_samples=args.patch_samples,
        stem_stride=args.stem_stride,
        use_bias=False,
        dropout_rate=0.0,
        in_channels=1,
        conv_channels=16,
    )
    dec_cfg_dict = dict(
        num_layers=4,
        num_heads=12,
        hidden_dim=768,
        max_seq_len=max(args.max_context_len, args.max_sensor_tokens),
        patch_samples=args.patch_samples,
        stem_stride=args.stem_stride,
        use_bias=False,
        dropout_rate=0.0,
        in_channels=args.code_dim,
    )
    rvq_cfg_dict = dict(
        channel_mode=args.channel_mode,
        codebook_size=args.codebook_size,
        code_dim=args.code_dim,
        num_stages=args.num_stages,
        commit_weight=args.commit_weight,
        rotation_trick=args.rotation_trick,
        stage_dropout_prob=args.stage_dropout_prob,
        jerk_weight=args.jerk_weight,
        mag_weight=args.mag_weight,
        scale_weight=args.scale_weight,
    )

    latest_ckpt = os.path.join(ckpt_dir, "latest.pt")
    best_ckpt = os.path.join(ckpt_dir, "best.pt")
    lm_source = locate_pretrained_lm("gpt2", args.local_gpt2_root)

    global_step = 0
    start_epoch = 0
    best_val_loss = float("inf")
    resumed_payload = None

    if os.path.exists(latest_ckpt):
        resumed_payload = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        enc_cfg_dict.update({k: resumed_payload["enc_cfg_dict"][k] for k in enc_cfg_dict if k in resumed_payload["enc_cfg_dict"]})
        dec_cfg_dict.update({k: resumed_payload["dec_cfg_dict"][k] for k in dec_cfg_dict if k in resumed_payload["dec_cfg_dict"]})
        rvq_cfg_dict.update(resumed_payload.get("rvq_cfg_dict", {}))
        model = TextAlignedGaitTokenizer(
            SensorTransformerConfig(**enc_cfg_dict),
            SensorTransformerConfig(**dec_cfg_dict),
            codebook_size=rvq_cfg_dict["codebook_size"],
            code_dim=rvq_cfg_dict["code_dim"],
            num_stages=rvq_cfg_dict["num_stages"],
            commit_weight=rvq_cfg_dict["commit_weight"],
            rotation_trick=rvq_cfg_dict["rotation_trick"],
            stage_dropout_prob=rvq_cfg_dict["stage_dropout_prob"],
            jerk_weight=rvq_cfg_dict["jerk_weight"],
            mag_weight=rvq_cfg_dict["mag_weight"],
            scale_weight=rvq_cfg_dict["scale_weight"],
            text_backbone_source=lm_source,
            init_text_embeddings=False,
        )
        cleaned_sd = {k.removeprefix("_orig_mod."): v for k, v in resumed_payload["model"].items()}
        model.load_state_dict(cleaned_sd)
        global_step = resumed_payload["global_step"]
        start_epoch = resumed_payload["epoch"] + (0 if resumed_payload.get("mid_epoch", False) else 1)
        best_val_loss = resumed_payload.get("best_val_loss", float("inf"))
    else:
        model = TextAlignedGaitTokenizer(
            SensorTransformerConfig(**enc_cfg_dict),
            SensorTransformerConfig(**dec_cfg_dict),
            codebook_size=args.codebook_size,
            code_dim=args.code_dim,
            num_stages=args.num_stages,
            commit_weight=args.commit_weight,
            rotation_trick=args.rotation_trick,
            stage_dropout_prob=args.stage_dropout_prob,
            jerk_weight=args.jerk_weight,
            mag_weight=args.mag_weight,
            scale_weight=args.scale_weight,
            text_backbone_source=lm_source,
            init_text_embeddings=True,
        )

    model.to(exec_ctx.device)
    grad_scaler = torch.amp.GradScaler(exec_ctx.device_kind, enabled=(exec_ctx.amp_dtype == "float16"))
    optimizer = model.build_adamw_optimizer(args.weight_decay, args.learning_rate, (args.beta1, args.beta2), exec_ctx.device_kind)
    if resumed_payload is not None and "optimizer" in resumed_payload:
        optimizer.load_state_dict(resumed_payload["optimizer"])
    resumed_payload = None

    if exec_ctx.distributed:
        model = DDP(model, device_ids=[exec_ctx.local_rank])
    unwrapped_model = model.module if exec_ctx.distributed else model

    steps_per_epoch = max(1, len(train_loader))
    lr_table = build_cosine_lr_schedule(
        args.learning_rate, args.min_lr, args.epochs, steps_per_epoch, warmup_epochs=args.warmup_epochs
    )
    ref_text_ids = text_stream.next_batch(with_targets=False)

    for epoch in range(start_epoch, args.epochs):
        train_sampler.set_epoch(epoch)
        t_window, logged_steps = time.time(), 0

        for step_idx, batch in enumerate(train_loader):
            cur_lr = lr_table[min(global_step, len(lr_table) - 1)] if args.use_lr_decay else args.learning_rate
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            if exec_ctx.distributed:
                model.require_backward_grad_sync = (step_idx + 1) % args.grad_accum_steps == 0

            patches, channel_ids, patch_indices, valid_mask = batch
            patches = patches.float().to(exec_ctx.device, non_blocking=True)
            channel_ids = channel_ids.to(exec_ctx.device, non_blocking=True)
            patch_indices = patch_indices.to(exec_ctx.device, non_blocking=True)
            valid_mask = valid_mask.to(exec_ctx.device, non_blocking=True)

            with exec_ctx.amp_scope:
                progress = global_step / max(1, args.epochs * steps_per_epoch)
                grl_weight = args.grl_max_weight * (2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0)
                recon_loss, align_loss, stats = model(
                    patches,
                    patches,
                    channel_ids=channel_ids,
                    patch_indices=patch_indices,
                    valid_mask=valid_mask,
                    grl_weight=grl_weight,
                    ref_text_ids=ref_text_ids,
                )
                scaled_loss = (recon_loss + align_loss) / args.grad_accum_steps

            grad_scaler.scale(scaled_loss).backward()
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
                ppl_str = "/".join(f"{stats.get(f'train/ppl_s{k}', 0.0):.0f}" for k in range(args.num_stages))
                act_str = "/".join(f"{100 * stats.get(f'train/active_s{k}', 0.0):.0f}%" for k in range(args.num_stages))
                print(
                    f"[Stage1] ep {epoch}/{args.epochs - 1} step [{step_idx + 1}/{steps_per_epoch}]: "
                    f"tot {stats['train/total_loss']:.4f}, wave {stats['train/wave_loss']:.4f}, "
                    f"jerk {stats['train/jerk_loss']:.4f}, "
                    f"mag {stats['train/mag_loss']:.4f}, scale {stats['train/scale_loss']:.4f}, "
                    f"rvq {stats['train/commit_loss']:.4f}, ppl[{ppl_str}] ({act_str}), "
                    f"disc_acc {stats.get('train/disc_acc', 0.0):.2f}, lr {cur_lr:.2e}, {ms_step:.0f} ms/step",
                    flush=True,
                )
                t_window, logged_steps = time.time(), 0

            if args.save_every_steps > 0 and (step_idx + 1) % args.save_every_steps == 0 and exec_ctx.is_main_rank:
                save_checkpoint_atomic(
                    {
                        "model": unwrapped_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "enc_cfg_dict": enc_cfg_dict,
                        "dec_cfg_dict": dec_cfg_dict,
                        "rvq_cfg_dict": rvq_cfg_dict,
                        "global_step": global_step + 1,
                        "epoch": epoch,
                        "mid_epoch": True,
                        "best_val_loss": best_val_loss,
                    },
                    latest_ckpt,
                )

            ref_text_ids = text_stream.next_batch(with_targets=False)
            global_step += 1

        if exec_ctx.is_main_rank:
            payload = {
                "model": unwrapped_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "enc_cfg_dict": enc_cfg_dict,
                "dec_cfg_dict": dec_cfg_dict,
                "rvq_cfg_dict": rvq_cfg_dict,
                "global_step": global_step,
                "epoch": epoch,
                "mid_epoch": False,
                "best_val_loss": best_val_loss,
            }
            save_checkpoint_atomic(payload, latest_ckpt)
            if (epoch + 1) % args.save_every_epochs == 0:
                save_checkpoint_atomic(payload, os.path.join(ckpt_dir, f"epoch-{epoch}.pt"))

            if val_loader is not None:
                val_stats = validate_tokenizer(
                    unwrapped_model, val_loader, exec_ctx, max_batches=args.val_max_batches
                )
                val_corpus.clear_cache()
                print(f"=== VAL Stage1 epoch {epoch}: total {val_stats['val/total_loss']:.4f} ===", flush=True)
                if math.isfinite(val_stats["val/total_loss"]) and val_stats["val/total_loss"] < best_val_loss:
                    best_val_loss = val_stats["val/total_loss"]
                    save_checkpoint_atomic(
                        {
                            "model": unwrapped_model.state_dict(),
                            "enc_cfg_dict": enc_cfg_dict,
                            "dec_cfg_dict": dec_cfg_dict,
                            "rvq_cfg_dict": rvq_cfg_dict,
                            "global_step": global_step,
                            "epoch": epoch,
                            "best_val_loss": best_val_loss,
                        },
                        best_ckpt,
                    )

    teardown_execution(exec_ctx)


def parse_args():
    p = argparse.ArgumentParser("LLM4Gait Stage-1 Text-Aligned RVQ Tokenizer Training")
    p.add_argument("--train_dir", type=str, required=True, help="Directory of pre-split upstream train .npz files")
    p.add_argument("--val_dir", type=str, default="", help="Directory of pre-split upstream val .npz files")
    p.add_argument("--text_dir", type=str, required=True, help="Directory containing GPT-2 BPE train.bin")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory for Stage-1 checkpoints")
    p.add_argument("--local_gpt2_root", type=str, default="", help="Optional local cache folder for GPT-2 weights")
    p.add_argument("--channel_mode", default="none", choices=["none", "axis_only"])
    p.add_argument("--patch_samples", default=PATCH_SAMPLES, type=int)
    p.add_argument("--stem_stride", default=STEM_STRIDE, type=int)
    p.add_argument("--max_sensor_tokens", default=MAX_SENSOR_TOKENS, type=int)
    p.add_argument("--max_context_len", default=1024, type=int)
    p.add_argument("--text_seq_len", default=256, type=int)
    p.add_argument("--per_corpus_cap", default=250000, type=int)
    p.add_argument("--codebook_size", default=1024, type=int)
    p.add_argument("--code_dim", default=128, type=int)
    p.add_argument("--num_stages", default=4, type=int)
    p.add_argument("--commit_weight", default=0.25, type=float)
    p.add_argument("--rotation_trick", default=True, action="store_true")
    p.add_argument("--no_rotation_trick", dest="rotation_trick", action="store_false")
    p.add_argument("--stage_dropout_prob", default=0.1, type=float)
    p.add_argument("--jerk_weight", default=0.5, type=float)
    p.add_argument("--mag_weight", default=0.5, type=float)
    p.add_argument("--scale_weight", default=0.2, type=float)
    p.add_argument("--grl_max_weight", default=0.2, type=float)
    p.add_argument("--shards_per_group", default=4, type=int)
    p.add_argument("--shard_cache_size", default=4, type=int)
    p.add_argument("--batch_size", default=128, type=int)
    p.add_argument("--text_batch_size", default=16, type=int)
    p.add_argument("--grad_accum_steps", default=2, type=int)
    p.add_argument("--epochs", default=10, type=int)
    p.add_argument("--warmup_epochs", default=1, type=int)
    p.add_argument("--learning_rate", default=1e-4, type=float)
    p.add_argument("--min_lr", default=1e-5, type=float)
    p.add_argument("--weight_decay", default=1e-4, type=float)
    p.add_argument("--beta1", default=0.9, type=float)
    p.add_argument("--beta2", default=0.999, type=float)
    p.add_argument("--max_grad_norm", default=1.0, type=float)
    p.add_argument("--use_lr_decay", default=True, action="store_true")
    p.add_argument("--save_every_epochs", default=2, type=int)
    p.add_argument("--save_every_steps", default=2000, type=int)
    p.add_argument("--val_max_batches", default=0, type=int, help="0 = evaluate full validation set")
    p.add_argument("--log_every", default=100, type=int)
    p.add_argument("--num_workers", default=2, type=int)
    p.add_argument("--seed", default=1337, type=int)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
