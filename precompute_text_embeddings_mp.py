#!/usr/bin/env python3
"""Precompute frozen ModernBERT masked-mean embeddings for the MP 2018.6.1 dataset.

Default output (relative to this project directory):
  data/text_cache/mp65413_modernbert_meanpool_fp16.npy
with matching .ids.json and .meta.json sidecars.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from data.mp_split_utils import load_valid_records, sha256_file
from data.mp_text_cache import CACHE_FORMAT, POOLING_NAME
from data.mp_split_utils import text_fingerprint


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", default="./data/dataset_mp2018_formation_energy_robocrys.json")
    parser.add_argument("--text_encoder_path", default="/root/models/ModernBERT-base")
    parser.add_argument(
        "--output",
        default="./data/text_cache/mp65413_modernbert_meanpool_fp16.npy",
    )
    parser.add_argument("--target", default="e_form")
    parser.add_argument("--text_field", default="description")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--cache_dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--compute_dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
    parser.add_argument("--save_every", type=int, default=500,
                        help="Save resumable progress after this many new samples")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def atomic_json(data, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def main():
    args = parse_args()
    if args.max_length < 8 or args.batch_size < 1 or args.save_every < 1:
        raise ValueError("max_length >= 8, batch_size >= 1 and save_every >= 1 are required")
    if args.text_field != "description":
        raise ValueError("This experiment currently uses the MP 2018.6.1 'description' field only")

    data_path = Path(args.data_path).expanduser().resolve()
    encoder_path = Path(args.text_encoder_path).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"MP 2018.6.1 dataset not found: {data_path}")
    if not encoder_path.is_dir():
        raise FileNotFoundError(f"Local text encoder directory not found: {encoder_path}")
    config_path = encoder_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Local encoder config.json not found: {config_path}")

    ids_path = Path(str(output_path) + ".ids.json")
    meta_path = Path(str(output_path) + ".meta.json")
    partial_path = output_path.with_name(output_path.name + ".partial.npy")
    progress_path = Path(str(output_path) + ".progress.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    final_files = (output_path, ids_path, meta_path)
    if args.overwrite:
        for path in (*final_files, partial_path, progress_path):
            path.unlink(missing_ok=True)
    elif any(path.exists() for path in final_files):
        raise FileExistsError(
            "A text cache already exists. Reuse it in training, or pass --overwrite "
            "to regenerate it."
        )

    print("=" * 78, flush=True)
    print("MP 2018.6.1 / ModernBERT OFFLINE TEXT EMBEDDING PRECOMPUTATION", flush=True)
    print(f"Dataset : {data_path}", flush=True)
    print(f"Encoder : {encoder_path}", flush=True)
    print(f"Output  : {output_path}", flush=True)
    print("Loading and validating MP 2018.6.1 records ...", flush=True)
    records, filtered, raw_count = load_valid_records(
        data_path, target=args.target, require_description=True, include_atoms=False
    )
    material_ids = list(records.keys())
    texts = [records[mid].get("_description", "") for mid in material_ids]
    n_records = len(material_ids)
    data_hash = sha256_file(data_path)
    text_hash = text_fingerprint(records, text_field=args.text_field)
    config_hash = sha256_file(config_path)

    from transformers import AutoConfig, AutoModel, AutoTokenizer
    encoder_config = AutoConfig.from_pretrained(
        str(encoder_path), trust_remote_code=True, local_files_only=True
    )
    model_type = str(getattr(encoder_config, "model_type", "")).lower()
    if "modernbert" not in model_type and "modernbert" not in encoder_path.name.lower():
        raise ValueError(
            f"Expected a ModernBERT checkpoint, got model_type={model_type!r} "
            f"at {encoder_path}. Check --text_encoder_path."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(encoder_path), trust_remote_code=True, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError("Tokenizer has no pad/eos/unk token to use for padding")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    model = AutoModel.from_pretrained(
        str(encoder_path), trust_remote_code=True, local_files_only=True
    ).to(device).eval()
    model.requires_grad_(False)
    hidden_size = int(getattr(model.config, "hidden_size", getattr(model.config, "d_model", 0)))
    if hidden_size <= 0:
        raise ValueError("Cannot infer hidden_size from local encoder config")

    cache_np_dtype = np.float16 if args.cache_dtype == "float16" else np.float32
    if args.compute_dtype == "auto":
        compute_dtype = torch.float16 if device.type == "cuda" else torch.float32
    else:
        compute_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[args.compute_dtype]
    use_autocast = device.type == "cuda" and compute_dtype != torch.float32

    signature = {
        "cache_format": CACHE_FORMAT,
        "dataset_family": "MP2018.6.1",
        "encoder_family": "ModernBERT",
        "model_type": model_type,
        "dataset_sha256": data_hash,
        "text_fingerprint": text_hash,
        "text_field": args.text_field,
        "target_filter": args.target,
        "encoder_name_or_path": str(encoder_path),
        "encoder_config_sha256": config_hash,
        "pooling": POOLING_NAME,
        "max_length": int(args.max_length),
        "hidden_size": hidden_size,
        "dtype": args.cache_dtype,
        "shape": [n_records, hidden_size],
    }

    start_row = 0
    if args.resume:
        if not partial_path.is_file() or not progress_path.is_file():
            raise FileNotFoundError(
                "--resume requires both the .partial.npy file and .progress.json state"
            )
        with progress_path.open("r", encoding="utf-8") as f:
            state = json.load(f)
        if state.get("signature") != signature:
            raise ValueError("Existing partial cache signature does not match this run")
        start_row = int(state.get("next_row", 0))
        if not 0 <= start_row <= n_records:
            raise ValueError(f"Invalid resume row {start_row}")
        vectors = np.lib.format.open_memmap(
            partial_path, mode="r+", dtype=cache_np_dtype, shape=(n_records, hidden_size)
        )
        print(f"[RESUME] continuing from row {start_row:,}/{n_records:,}", flush=True)
    else:
        if partial_path.exists() or progress_path.exists():
            raise FileExistsError(
                "An incomplete cache exists. Resume with --resume or remove the partial files."
            )
        vectors = np.lib.format.open_memmap(
            partial_path, mode="w+", dtype=cache_np_dtype, shape=(n_records, hidden_size)
        )
        atomic_json({"signature": signature, "next_row": 0}, progress_path)

    print(
        f"[DATA] raw={raw_count:,} valid={n_records:,} filtered={filtered}", flush=True
    )
    print(
        f"[MODEL] device={device} hidden_size={hidden_size} max_length={args.max_length} "
        f"compute_dtype={compute_dtype} cache_dtype={args.cache_dtype}", flush=True
    )

    start_time = time.monotonic()
    next_save = ((start_row // args.save_every) + 1) * args.save_every
    for batch_start in range(start_row, n_records, args.batch_size):
        batch_end = min(batch_start + args.batch_size, n_records)
        batch_texts = texts[batch_start:batch_end]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device, non_blocking=True) for key, value in encoded.items()}
        with torch.inference_mode():
            if use_autocast:
                with torch.autocast(device_type="cuda", dtype=compute_dtype):
                    outputs = model(**encoded)
            else:
                outputs = model(**encoded)
            hidden = outputs.last_hidden_state.float()
            mask = encoded["attention_mask"].unsqueeze(-1).to(dtype=hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        vectors[batch_start:batch_end] = pooled.cpu().numpy().astype(cache_np_dtype, copy=False)

        if batch_end >= next_save or batch_end == n_records:
            vectors.flush()
            atomic_json({"signature": signature, "next_row": batch_end}, progress_path)
            elapsed = max(time.monotonic() - start_time, 1e-6)
            speed = max(batch_end - start_row, 0) / elapsed
            percent = 100.0 * batch_end / n_records
            gpu_mem = ""
            if device.type == "cuda":
                gpu_mem = f" | GPU peak={torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GiB"
            print(
                f"[PROGRESS] {batch_end:,}/{n_records:,} ({percent:5.1f}%) "
                f"| {speed:.1f} samples/s | elapsed={elapsed/60:.1f} min{gpu_mem}",
                flush=True,
            )
            while next_save <= batch_end:
                next_save += args.save_every

    vectors.flush()
    del vectors
    os.replace(partial_path, output_path)

    # Sidecars are written atomically; the metadata is the final validity marker.
    ids_tmp = ids_path.with_name(ids_path.name + ".tmp")
    with ids_tmp.open("w", encoding="utf-8") as f:
        json.dump(material_ids, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(ids_tmp, ids_path)

    metadata = dict(signature)
    metadata.update({
        "raw_count": raw_count,
        "valid_count": n_records,
        "filtered_counts": filtered,
        "material_ids_sha256": sha256_bytes("\n".join(material_ids).encode("utf-8")),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    atomic_json(metadata, meta_path)
    progress_path.unlink(missing_ok=True)

    elapsed = time.monotonic() - start_time
    print("=" * 78, flush=True)
    print(f"[SUCCESS] cache: {output_path}", flush=True)
    print(f"[SUCCESS] IDs  : {ids_path}", flush=True)
    print(f"[SUCCESS] meta : {meta_path}", flush=True)
    print(f"[SHAPE] {metadata['shape']} dtype={args.cache_dtype}", flush=True)
    print(f"[TIME] {elapsed/60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
