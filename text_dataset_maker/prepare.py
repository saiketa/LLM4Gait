"""
Streaming OpenWebText GPT-2 BPE tokenizer for LLM4Gait (`train.bin` & `val.bin`).

Streams official `Skylion007/openwebtext` Parquet shards sequentially with background
prefetching, batch-encodes documents with `tiktoken` (`gpt2` encoding + EOT token 50256),
and writes contiguous `np.uint16` memory-mapped binary files (`train.bin`, `val.bin`)
directly consumed by `BinaryTextStream` in Stage 1, Stage 2, and Stage 3.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
import shutil
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tiktoken

PARQUET_API_URL = "https://huggingface.co/api/datasets/Skylion007/openwebtext/parquet"
USER_AGENT = "LLM4Gait-TextPrepare/1.0"


def fetch_parquet_urls(max_shards: Optional[int] = None) -> List[str]:
    req = urllib.request.Request(PARQUET_API_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    urls: List[str] = data["plain_text"]["train"]
    if max_shards is not None and max_shards > 0:
        urls = urls[:max_shards]
    return urls


def download_shard_with_retry(url: str, dst_path: str, retries: int = 5) -> str:
    tmp_path = dst_path + ".part"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=4 * 1024 * 1024)
            os.replace(tmp_path, dst_path)
            return dst_path
        except Exception as exc:
            if attempt + 1 == retries:
                raise RuntimeError(f"Failed downloading {url} after {retries} retries: {exc}") from exc
            time.sleep(2**attempt)
    return dst_path


def tokenize_texts_to_u16(
    texts: List[str],
    enc: tiktoken.Encoding,
    num_threads: int,
) -> np.ndarray:
    """Batch-encode strings with GPT-2 BPE (`eot_token=50256`) and flatten to `np.uint16`."""
    if not texts:
        return np.empty((0,), dtype=np.uint16)
    ids_batch = enc.encode_ordinary_batch(texts, num_threads=num_threads)
    eot = enc.eot_token
    for ids in ids_batch:
        ids.append(eot)
    list_arr = pa.array(ids_batch, type=pa.list_(pa.uint16()))
    return list_arr.values.to_numpy(zero_copy_only=False)


def process_parquet_shard(
    parquet_path: str,
    shard_idx: int,
    enc: tiktoken.Encoding,
    train_f,
    val_f,
    val_ratio: float = 0.0005,
    seed: int = 2357,
    batch_docs: int = 20_000,
    num_threads: int = 4,
) -> Tuple[int, int, int]:
    """Stream batches from one Parquet shard, split train/val deterministically, and write `uint16` bytes."""
    rng = np.random.default_rng(seed + shard_idx * 100_003)
    pf = pq.ParquetFile(parquet_path)
    n_docs = 0
    n_train_toks = 0
    n_val_toks = 0

    for record_batch in pf.iter_batches(batch_size=batch_docs, columns=["text"]):
        col = record_batch.column(0).to_pylist()
        if not col:
            continue
        n = len(col)
        n_docs += n
        is_val = rng.random(n) < val_ratio

        if is_val.any():
            train_texts = [t for t, v in zip(col, is_val) if not v and t]
            val_texts = [t for t, v in zip(col, is_val) if v and t]
        else:
            train_texts = [t for t in col if t]
            val_texts = []

        if train_texts:
            tr_u16 = tokenize_texts_to_u16(train_texts, enc, num_threads=num_threads)
            train_f.write(tr_u16.tobytes())
            n_train_toks += int(tr_u16.size)

        if val_texts:
            va_u16 = tokenize_texts_to_u16(val_texts, enc, num_threads=num_threads)
            val_f.write(va_u16.tobytes())
            n_val_toks += int(va_u16.size)

    return n_docs, n_train_toks, n_val_toks


def run_prepare(
    out_dir: str,
    work_dir: str = "./tmp_openwebtext_work",
    val_ratio: float = 0.0005,
    seed: int = 2357,
    max_shards: Optional[int] = None,
    num_threads: Optional[int] = None,
    log_path: Optional[str] = None,
) -> Dict[str, object]:
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    dl_dir = os.path.join(work_dir, "shards")
    os.makedirs(dl_dir, exist_ok=True)

    n_threads = num_threads or max(2, (os.cpu_count() or 2))

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(line + "\n")

    final_train = os.path.join(out_dir, "train.bin")
    final_val = os.path.join(out_dir, "val.bin")
    if os.path.isfile(final_train) and os.path.getsize(final_train) > 100_000_000 and os.path.isfile(final_val):
        tr_tokens = os.path.getsize(final_train) // 2
        va_tokens = os.path.getsize(final_val) // 2
        log(f"Found existing dataset in {out_dir}: train={tr_tokens:,} tokens, val={va_tokens:,} tokens.")
        return {"train_tokens": tr_tokens, "val_tokens": va_tokens, "skipped": True}

    urls = fetch_parquet_urls(max_shards=max_shards)
    total_shards = len(urls)
    log(f"Starting OpenWebText tokenization: {total_shards} Parquet shards, threads={n_threads}")

    stage_train = os.path.join(work_dir, "train.bin")
    stage_val = os.path.join(work_dir, "val.bin")
    state_file = os.path.join(work_dir, "resume_state.json")

    start_shard = 0
    total_docs = 0
    total_train_tokens = 0
    total_val_tokens = 0

    if os.path.isfile(state_file) and os.path.isfile(stage_train) and os.path.isfile(stage_val):
        with open(state_file, "r", encoding="utf-8") as sf:
            st = json.load(sf)
        if st.get("total_shards") == total_shards:
            start_shard = int(st["next_shard"])
            total_docs = int(st["total_docs"])
            total_train_tokens = int(st["total_train_tokens"])
            total_val_tokens = int(st["total_val_tokens"])
            with open(stage_train, "r+b") as tf:
                tf.truncate(total_train_tokens * 2)
            with open(stage_val, "r+b") as vf:
                vf.truncate(total_val_tokens * 2)
            log(f"Resuming from shard {start_shard}/{total_shards} (train_tokens={total_train_tokens:,})")

    enc = tiktoken.get_encoding("gpt2")
    mode = "ab" if start_shard > 0 else "wb"
    t0 = time.time()

    with open(stage_train, mode, buffering=8 * 1024 * 1024) as train_f, open(
        stage_val, mode, buffering=2 * 1024 * 1024
    ) as val_f, ThreadPoolExecutor(max_workers=2) as prefetch_pool:
        futures: Dict[int, Future] = {}
        for pre_idx in range(start_shard, min(total_shards, start_shard + 2)):
            p_dst = os.path.join(dl_dir, f"shard_{pre_idx:04d}.parquet")
            futures[pre_idx] = prefetch_pool.submit(download_shard_with_retry, urls[pre_idx], p_dst)

        for s_idx in range(start_shard, total_shards):
            nxt = s_idx + 2
            if nxt < total_shards:
                p_dst_nxt = os.path.join(dl_dir, f"shard_{nxt:04d}.parquet")
                futures[nxt] = prefetch_pool.submit(download_shard_with_retry, urls[nxt], p_dst_nxt)

            shard_path = futures.pop(s_idx).result()
            t_s = time.time()
            nd, ntr, nva = process_parquet_shard(
                shard_path,
                shard_idx=s_idx,
                enc=enc,
                train_f=train_f,
                val_f=val_f,
                val_ratio=val_ratio,
                seed=seed,
                num_threads=n_threads,
            )
            train_f.flush()
            val_f.flush()
            try:
                os.remove(shard_path)
            except OSError:
                pass

            total_docs += nd
            total_train_tokens += ntr
            total_val_tokens += nva

            with open(state_file, "w", encoding="utf-8") as sf:
                json.dump(
                    {
                        "total_shards": total_shards,
                        "next_shard": s_idx + 1,
                        "total_docs": total_docs,
                        "total_train_tokens": total_train_tokens,
                        "total_val_tokens": total_val_tokens,
                    },
                    sf,
                )

            elapsed = time.time() - t0
            done_cnt = s_idx - start_shard + 1
            rem_cnt = total_shards - (s_idx + 1)
            eta_min = (elapsed / max(1, done_cnt)) * rem_cnt / 60.0
            log(
                f"[Shard {s_idx + 1:02d}/{total_shards}] +{nd:,} docs ({time.time() - t_s:.1f}s) | "
                f"train={total_train_tokens / 1e9:.3f}B toks ({total_train_tokens * 2 / 1024**3:.2f} GB), "
                f"val={total_val_tokens / 1e6:.2f}M toks | ETA={eta_min:.1f}m"
            )

    if os.path.abspath(work_dir) != os.path.abspath(out_dir):
        log(f"Copying binary outputs to {out_dir} ...")
        for fname in ("val.bin", "train.bin"):
            src = os.path.join(work_dir, fname)
            dst = os.path.join(out_dir, fname)
            tmp_dst = dst + ".tmp"
            with open(src, "rb") as fsrc, open(tmp_dst, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst, length=16 * 1024 * 1024)
            os.replace(tmp_dst, dst)
            os.remove(src)
            log(f"  [SAVED] {dst} ({os.path.getsize(dst) / (1024**2):.1f} MB)")

    m_tr = np.memmap(final_train, dtype=np.uint16, mode="r")
    m_va = np.memmap(final_val, dtype=np.uint16, mode="r")
    assert len(m_tr) == total_train_tokens and int(m_tr.max()) <= 50256
    assert len(m_va) == total_val_tokens and int(m_va.max()) <= 50256

    meta = {
        "dataset": "Skylion007/openwebtext",
        "encoding": "gpt2",
        "dtype": "uint16",
        "shards_processed": total_shards,
        "total_docs": total_docs,
        "train_tokens": total_train_tokens,
        "val_tokens": total_val_tokens,
        "train_size_bytes": os.path.getsize(final_train),
        "val_size_bytes": os.path.getsize(final_val),
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)

    log(f"Completed OpenWebText preparation in {meta['elapsed_minutes']} min.")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser("OpenWebText GPT-2 BPE uint16 binary dataset builder")
    parser.add_argument(
        "--out_dir",
        default=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "text_data")),
        help="Destination folder for train.bin and val.bin",
    )
    parser.add_argument("--work_dir", default="./tmp_openwebtext_work", help="Local temporary staging folder")
    parser.add_argument("--val_ratio", default=0.0005, type=float)
    parser.add_argument("--seed", default=2357, type=int)
    parser.add_argument("--max_shards", default=None, type=int, help="Optional shard cap (None = all shards)")
    parser.add_argument("--num_threads", default=None, type=int)
    parser.add_argument("--log_path", default=None, type=str)
    args = parser.parse_args()

    run_prepare(
        out_dir=args.out_dir,
        work_dir=args.work_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_shards=args.max_shards,
        num_threads=args.num_threads,
        log_path=args.log_path,
    )


if __name__ == "__main__":
    main()
