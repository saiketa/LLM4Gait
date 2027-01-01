"""
Stage 2 (LLM4Gait): Multi-Channel Block-Causal Sensor + Text Autoregressive Pretraining.

Uses the frozen Stage-1 `DisentangledRVQAutoencoder` to extract Stage-0 discrete gait code
targets for causal next-patch prediction alongside joint text language modeling.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import math
import os
import time

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from configs.tasks import MAX_SENSOR_TOKENS, PATCH_SAMPLES, STEM_STRIDE
from data.pretrain_corpus import BinaryTextStream, GroupedShardSampler, InertialCorpusDataset
from models.gait_tokenizer import DisentangledRVQAutoencoder
from models.language_backbone import BackboneConfig
from models.sensor_backbone import SensorTransformerConfig
from models.llm4gait_model import LLM4GaitModel
from utils.runtime import (
    ExecutionContext,
    build_cosine_lr_schedule,
    load_weights_payload,
    save_checkpoint_atomic,
    setup_execution,
    teardown_execution,
)


def load_frozen_autoencoder(tokenizer_ckpt: str, patch_samples: int, stem_stride: int):
    """Load frozen Stage-1 RVQ autoencoder for causal next-patch code target extraction."""
    payload = load_weights_payload(tokenizer_ckpt)
    enc_cfg = dict(
        num_layers=12,
        num_heads=12,
        hidden_dim=768,
        max_seq_len=1024,
        patch_samples=patch_samples,
        stem_stride=stem_stride,
        use_bias=False,
        dropout_rate=0.0,
        in_channels=1,
        conv_channels=16,
    )
    dec_cfg = dict(
        num_layers=4,
        num_heads=12,
        hidden_dim=768,
        max_seq_len=1024,
        patch_samples=patch_samples,
        stem_stride=stem_stride,
        use_bias=False,
        dropout_rate=0.0,
        in_channels=128,
    )
    for k in enc_cfg:
        if k in payload.get("enc_cfg_dict", {}):
            enc_cfg[k] = payload["enc_cfg_dict"][k]
    for k in dec_cfg:
        if k in payload.get("dec_cfg_dict", {}):
            dec_cfg[k] = payload["dec_cfg_dict"][k]

    rvq_cfg = payload.get("rvq_cfg_dict", {})
    codebook_size = int(rvq_cfg.get("codebook_size", 1024))
    code_dim = int(rvq_cfg.get("code_dim", 128))
    num_stages = int(rvq_cfg.get("num_stages", 4))

    tok_weights = {k.removeprefix("_orig_mod."): v for k, v in payload["model"].items()}
    ae_weights = OrderedDict(
        (k[len("autoencoder."):], v) for k, v in tok_weights.items() if k.startswith("autoencoder.")
    )

    autoencoder = DisentangledRVQAutoencoder(
        SensorTransformerConfig(**enc_cfg),
        SensorTransformerConfig(**dec_cfg),
        codebook_size=codebook_size,
        code_dim=code_dim,
        num_stages=num_stages,
        commit_weight=float(rvq_cfg.get("commit_weight", 0.25)),
        rotation_trick=bool(rvq_cfg.get("rotation_trick", True)),
        stage_dropout_prob=0.0,
    )
    autoencoder.load_state_dict(ae_weights)
    autoencoder.eval()
    for p in autoencoder.parameters():
        p.requires_grad = False
    return autoencoder, enc_cfg, codebook_size


@torch.no_grad()
def validate_pretraining(
    model,
    autoencoder: DisentangledRVQAutoencoder,
    loader: DataLoader,
    exec_ctx: ExecutionContext,
    max_batches: int = 0,
):
    unwrapped = model.module if hasattr(model, "module") else model
    unwrapped.eval()
    losses, accs = [], []
    vocab_offset = unwrapped.lm_backbone.cfg.text_vocab_size

    for step_idx, batch in enumerate(loader):
        if max_batches > 0 and step_idx >= max_batches:
            break
        patches, channel_ids, patch_indices, valid_mask, causal_mask, active_counts, valid_counts = batch
        patches = patches.float().to(exec_ctx.device, non_blocking=True)
        channel_ids = channel_ids.to(exec_ctx.device, non_blocking=True)
        patch_indices = patch_indices.to(exec_ctx.device, non_blocking=True)
        valid_mask = valid_mask.to(exec_ctx.device, non_blocking=True)
        causal_mask = causal_mask.to(exec_ctx.device, non_blocking=True)

        with exec_ctx.amp_scope:
            sensor_targets = torch.full(
                (patches.size(0), patches.size(1)),
                fill_value=-1 - vocab_offset,
                dtype=torch.long,
                device=exec_ctx.device,
            )
            code_ids = autoencoder.extract_code_ids(patches, channel_ids, patch_indices, valid_mask, stage_index=0)
            for b, (n_act, n_val) in enumerate(zip(active_counts, valid_counts)):
                na, nv = int(n_act), int(n_val)
                if nv > na:
                    sensor_targets[b, : nv - na] = code_ids[b, na:nv]
            _, stats, _ = unwrapped(
                patches=patches,
                sensor_targets=sensor_targets,
                channel_ids=channel_ids,
                patch_indices=patch_indices,
                valid_mask=valid_mask,
                sensor_attn_mask=causal_mask,
            )
        losses.append(float(stats["val/loss"]))
        accs.append(float(stats["val/accuracy"]))

    unwrapped.train()
    return (float(np.mean(losses)) if losses else float("nan"), float(np.mean(accs)) if accs else 0.0)


def main(args):
    exec_ctx = setup_execution(args.seed)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints", f"llm4gait-{args.scale}")
    if exec_ctx.is_main_rank:
        os.makedirs(ckpt_dir, exist_ok=True)
        print(
            f"[Stage 2 Pretraining] scale={args.scale} device={exec_ctx.device} dtype={exec_ctx.amp_dtype} "
            f"channel_mode={args.channel_mode} sensor_bs={args.sensor_batch_size}x{args.grad_accum_steps}",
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
        causal_mode=True,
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
        batch_size=args.sensor_batch_size,
        num_workers=args.num_workers,
        pin_memory=(exec_ctx.device_kind == "cuda"),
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
            causal_mode=True,
            shard_cache_size=1,
        )
        val_sampler = GroupedShardSampler(
            val_corpus.sample_shard_ids,
            shuffle=False,
            shards_per_group=1,
            seed=args.seed,
            rank=exec_ctx.rank,
            world_size=exec_ctx.world_size,
        )
        val_loader = DataLoader(
            val_corpus,
            sampler=val_sampler,
            batch_size=args.sensor_batch_size,
            num_workers=0,
            pin_memory=(exec_ctx.device_kind == "cuda"),
            drop_last=False,
        )

    autoencoder, enc_cfg_dict, codebook_size = load_frozen_autoencoder(
        args.tokenizer_ckpt, args.patch_samples, args.stem_stride
    )
    autoencoder.to(exec_ctx.device)

    scale_to_arch = {"B": "gpt2", "L": "gpt2-medium", "XL": "gpt2-xl"}
    arch_name = scale_to_arch[args.scale]
    latest_ckpt = os.path.join(ckpt_dir, "latest.pt")
    best_ckpt = os.path.join(ckpt_dir, "best.pt")

    global_step = 0
    start_epoch = 0
    best_val_loss = float("inf")
    lm_cfg_dict = dict(
        num_layers=12,
        num_heads=12,
        hidden_dim=768,
        max_context_len=args.max_context_len,
        use_bias=False,
        text_vocab_size=50257,
        dropout_rate=0.0,
    )
    resumed_payload = None

    if os.path.exists(latest_ckpt):
        resumed_payload = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        for k in ("num_layers", "num_heads", "hidden_dim", "max_context_len", "use_bias", "text_vocab_size"):
            lm_cfg_dict[k] = resumed_payload["lm_cfg_dict"][k]
        model = LLM4GaitModel(
            BackboneConfig(**lm_cfg_dict),
            tokenizer_ckpt=args.tokenizer_ckpt,
            init_mode="scratch",
            sensor_hidden_dim=enc_cfg_dict["hidden_dim"],
            sensor_codebook_size=codebook_size,
            patch_samples=enc_cfg_dict["patch_samples"],
            stem_stride=enc_cfg_dict["stem_stride"],
        )
        model.load_checkpoint_weights(resumed_payload["model"])
        global_step = resumed_payload["global_step"]
        start_epoch = resumed_payload["epoch"] + (0 if resumed_payload.get("mid_epoch", False) else 1)
        best_val_loss = resumed_payload.get("best_val_loss", float("inf"))
    else:
        model = LLM4GaitModel(
            BackboneConfig(**lm_cfg_dict),
            tokenizer_ckpt=args.tokenizer_ckpt,
            init_mode=arch_name,
            sensor_hidden_dim=enc_cfg_dict["hidden_dim"],
            sensor_codebook_size=codebook_size,
            patch_samples=enc_cfg_dict["patch_samples"],
            stem_stride=enc_cfg_dict["stem_stride"],
            local_gpt2_root=args.local_gpt2_root,
        )
        for k in ("num_layers", "num_heads", "hidden_dim", "max_context_len", "use_bias", "text_vocab_size"):
            lm_cfg_dict[k] = getattr(model.lm_backbone.cfg, k)

    model.to(exec_ctx.device)
    grad_scaler = torch.amp.GradScaler(exec_ctx.device_kind, enabled=(exec_ctx.amp_dtype == "float16"))
    optimizer = model.build_adamw_optimizer(args.weight_decay, args.learning_rate, (args.beta1, args.beta2), exec_ctx.device_kind)
    if resumed_payload is not None and "optimizer" in resumed_payload:
        optimizer.load_state_dict(resumed_payload["optimizer"])
    resumed_payload = None

    if exec_ctx.distributed:
        model = DDP(model, device_ids=[exec_ctx.local_rank])
    unwrapped_model = model.module if exec_ctx.distributed else model
    vocab_offset = unwrapped_model.lm_backbone.cfg.text_vocab_size

    steps_per_epoch = max(1, len(train_loader))
    lr_table = build_cosine_lr_schedule(
        args.learning_rate, args.min_lr, args.epochs, steps_per_epoch, warmup_epochs=args.warmup_epochs
    )
    text_in, text_tgt = text_stream.next_batch(with_targets=True)

    t_window, logged_steps = time.time(), 0
    for epoch in range(start_epoch, args.epochs):
        train_sampler.set_epoch(epoch)
        for step_idx, batch in enumerate(train_loader):
            cur_lr = lr_table[min(global_step, len(lr_table) - 1)] if args.use_lr_decay else args.learning_rate
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            patches, channel_ids, patch_indices, valid_mask, causal_mask, active_counts, valid_counts = batch
            patches = patches.float().to(exec_ctx.device, non_blocking=True)
            channel_ids = channel_ids.to(exec_ctx.device, non_blocking=True)
            patch_indices = patch_indices.to(exec_ctx.device, non_blocking=True)
            valid_mask = valid_mask.to(exec_ctx.device, non_blocking=True)
            causal_mask = causal_mask.to(exec_ctx.device, non_blocking=True)

            with torch.no_grad(), exec_ctx.amp_scope:
                sensor_targets = torch.full(
                    (patches.size(0), patches.size(1)),
                    fill_value=-1 - vocab_offset,
                    dtype=torch.long,
                    device=exec_ctx.device,
                )
                code_ids = autoencoder.extract_code_ids(patches, channel_ids, patch_indices, valid_mask, stage_index=0)
                for b, (n_act, n_val) in enumerate(zip(active_counts, valid_counts)):
                    na, nv = int(n_act), int(n_val)
                    if nv > na:
                        sensor_targets[b, : nv - na] = code_ids[b, na:nv]

            if exec_ctx.distributed:
                model.require_backward_grad_sync = (step_idx + 1) % args.grad_accum_steps == 0

            with exec_ctx.amp_scope:
                loss_sensor, stats_sensor, _ = model(
                    patches=patches,
                    sensor_targets=sensor_targets,
                    channel_ids=channel_ids,
                    patch_indices=patch_indices,
                    valid_mask=valid_mask,
                    sensor_attn_mask=causal_mask,
                )
                loss_text, stats_text, _ = model(text_ids=text_in, text_targets=text_tgt)
                total_loss = (loss_sensor + loss_text) / args.grad_accum_steps

            grad_scaler.scale(total_loss).backward()
            if (step_idx + 1) % args.grad_accum_steps == 0:
                if args.max_grad_norm > 0.0:
                    grad_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                grad_scaler.step(optimizer)
                grad_scaler.update()
                optimizer.zero_grad(set_to_none=True)

            text_in, text_tgt = text_stream.next_batch(with_targets=True)
            logged_steps += 1

            if (global_step + 1) % args.log_every == 0 and exec_ctx.is_main_rank:
                ms_step = (max(1e-6, time.time() - t_window) / logged_steps) * 1000.0
                print(
                    f"[Stage2] ep {epoch}/{args.epochs - 1} step [{step_idx + 1}/{steps_per_epoch}]: "
                    f"sensor_loss {stats_sensor['train/loss']:.4f} (acc {100 * stats_sensor['train/accuracy']:.2f}%), "
                    f"text_loss {stats_text['train/loss']:.4f}, lr {cur_lr:.2e}, {ms_step:.0f} ms/step",
                    flush=True,
                )
                t_window, logged_steps = time.time(), 0

            if args.save_every_steps > 0 and (step_idx + 1) % args.save_every_steps == 0 and exec_ctx.is_main_rank:
                save_checkpoint_atomic(
                    {
                        "model": unwrapped_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "lm_cfg_dict": lm_cfg_dict,
                        "enc_cfg_dict": enc_cfg_dict,
                        "channel_mode": args.channel_mode,
                        "global_step": global_step + 1,
                        "epoch": epoch,
                        "mid_epoch": True,
                        "best_val_loss": best_val_loss,
                    },
                    latest_ckpt,
                )
            global_step += 1

        if exec_ctx.is_main_rank:
            payload = {
                "model": unwrapped_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lm_cfg_dict": lm_cfg_dict,
                "enc_cfg_dict": enc_cfg_dict,
                "channel_mode": args.channel_mode,
                "global_step": global_step,
                "epoch": epoch,
                "mid_epoch": False,
                "best_val_loss": best_val_loss,
            }
            save_checkpoint_atomic(payload, latest_ckpt)
            if (epoch + 1) % args.save_every_epochs == 0:
                save_checkpoint_atomic(payload, os.path.join(ckpt_dir, f"epoch-{epoch}.pt"))

            if val_loader is not None:
                val_loss, val_acc = validate_pretraining(
                    unwrapped_model, autoencoder, val_loader, exec_ctx, max_batches=args.val_max_batches
                )
                val_corpus.clear_cache()
                print(f"=== VAL Stage2 epoch {epoch}: sensor_loss {val_loss:.4f}, acc {100 * val_acc:.2f}% ===", flush=True)
                if math.isfinite(val_loss) and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint_atomic(
                        {
                            "model": unwrapped_model.state_dict(),
                            "lm_cfg_dict": lm_cfg_dict,
                            "enc_cfg_dict": enc_cfg_dict,
                            "channel_mode": args.channel_mode,
                            "global_step": global_step,
                            "epoch": epoch,
                            "best_val_loss": best_val_loss,
                        },
                        best_ckpt,
                    )

    teardown_execution(exec_ctx)


def parse_args():
    p = argparse.ArgumentParser("LLM4Gait Stage-2 Causal Multimodal Pretraining")
    p.add_argument("--train_dir", type=str, required=True, help="Directory of pre-split upstream train .npz files")
    p.add_argument("--val_dir", type=str, default="", help="Directory of pre-split upstream val .npz files")
    p.add_argument("--text_dir", type=str, required=True, help="Directory containing GPT-2 BPE train.bin")
    p.add_argument("--tokenizer_ckpt", type=str, required=True, help="Path to Stage-1 tokenizer checkpoint")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory for Stage-2 checkpoints")
    p.add_argument("--local_gpt2_root", type=str, default="", help="Optional local cache folder for GPT-2 weights")
    p.add_argument("--scale", default="B", choices=["B", "L", "XL"])
    p.add_argument("--channel_mode", default="none", choices=["none", "axis_only"])
    p.add_argument("--patch_samples", default=PATCH_SAMPLES, type=int)
    p.add_argument("--stem_stride", default=STEM_STRIDE, type=int)
    p.add_argument("--max_sensor_tokens", default=MAX_SENSOR_TOKENS, type=int)
    p.add_argument("--max_context_len", default=1024, type=int)
    p.add_argument("--text_seq_len", default=256, type=int)
    p.add_argument("--per_corpus_cap", default=250000, type=int)
    p.add_argument("--shards_per_group", default=4, type=int)
    p.add_argument("--shard_cache_size", default=4, type=int)
    p.add_argument("--sensor_batch_size", default=128, type=int)
    p.add_argument("--text_batch_size", default=8, type=int)
    p.add_argument("--grad_accum_steps", default=1, type=int)
    p.add_argument("--epochs", default=10, type=int)
    p.add_argument("--warmup_epochs", default=1, type=int)
    p.add_argument("--learning_rate", default=3e-4, type=float)
    p.add_argument("--min_lr", default=3e-5, type=float)
    p.add_argument("--weight_decay", default=0.1, type=float)
    p.add_argument("--beta1", default=0.9, type=float)
    p.add_argument("--beta2", default=0.95, type=float)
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
