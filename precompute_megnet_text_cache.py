#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Precompute one aligned ModernBERT mean-pooled text vector per MEGNet record.

Input:
  - MEGNet-template JSON array with fields such as:
      id, description, atoms, e_form, ...
  - split JSON:
      {"train": [...], "validation": [...], "test": [...]}

Outputs:
  <prefix>.npy             float16 [N, hidden_size], in dataset JSON order
  <prefix>_ids.json        IDs in exactly the same row order
  <prefix>_split_indices.json
  <prefix>_manifest.json

The reader sanitizes bare NaN/Infinity tokens outside JSON strings to null
before passing the stream to ijson. This is needed for MEGNet-derived files
that retain non-standard JSON NaN values in unrelated property fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

try:
    import ijson
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'ijson'. Install it in the fusiformer environment: "
        "pip install ijson"
    ) from exc


LOGGER = logging.getLogger("megnet_text_cache")


class NonFiniteSanitizingReader:
    """Binary reader that replaces bare NaN/Infinity tokens outside strings."""

    TOKENS = (b"-Infinity", b"Infinity", b"NaN")
    WORD_BYTES = set(
        b"abcdefghijklmnopqrstuvwxyz"
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        b"0123456789_"
    )

    def __init__(self, raw, chunk_size: int = 1 << 20):
        self.raw = raw
        self.chunk_size = chunk_size
        self.pending = b""
        self.output = bytearray()
        self.eof = False
        self.in_string = False
        self.escape = False
        self.previous_source_byte: Optional[int] = None

    def _sanitize_prefix(self, data: bytes, final: bool) -> Tuple[bytes, bytes]:
        # Retain enough tail bytes to recognize tokens split across read chunks.
        limit = len(data) if final else max(0, len(data) - 16)
        out = bytearray()
        i = 0

        while i < limit:
            b = data[i]

            if self.in_string:
                out.append(b)
                if self.escape:
                    self.escape = False
                elif b == 0x5C:  # backslash
                    self.escape = True
                elif b == 0x22:  # quote
                    self.in_string = False
                self.previous_source_byte = b
                i += 1
                continue

            if b == 0x22:  # opening quote
                self.in_string = True
                out.append(b)
                self.previous_source_byte = b
                i += 1
                continue

            replacement = None
            for token in self.TOKENS:
                if not data.startswith(token, i):
                    continue
                end = i + len(token)
                if end > len(data):
                    continue

                before = self.previous_source_byte
                after = data[end] if end < len(data) else None
                left_ok = before is None or before not in self.WORD_BYTES
                right_ok = (
                    (after is not None and after not in self.WORD_BYTES)
                    or (final and after is None)
                )
                if left_ok and right_ok:
                    replacement = token
                    break

            if replacement is not None:
                out.extend(b"null")
                self.previous_source_byte = data[i + len(replacement) - 1]
                i += len(replacement)
            else:
                out.append(b)
                self.previous_source_byte = b
                i += 1

        # Return from the actual consumed position.
        # A non-finite token may cross the nominal processing boundary.
        # Using data[limit:] would duplicate already-consumed token bytes.
        return bytes(out), data[i:]

    def _pump(self):
        if self.eof:
            return

        chunk = self.raw.read(self.chunk_size)
        if chunk:
            data = self.pending + chunk
            clean, self.pending = self._sanitize_prefix(data, final=False)
            self.output.extend(clean)
        else:
            self.eof = True
            clean, self.pending = self._sanitize_prefix(self.pending, final=True)
            self.output.extend(clean)
            if self.pending:
                # Normally empty after final=True; retain defensive handling.
                self.output.extend(self.pending)
                self.pending = b""

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""

        if size is None or size < 0:
            while not self.eof:
                self._pump()
            result = bytes(self.output)
            self.output.clear()
            return result

        while len(self.output) < size and not self.eof:
            self._pump()

        result = bytes(self.output[:size])
        del self.output[:size]
        return result


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_split_ids(path: Path) -> Dict[str, List[str]]:
    with path.open("r", encoding="utf-8") as handle:
        obj = json.load(handle)

    if isinstance(obj, dict) and isinstance(obj.get("splits"), dict):
        obj = obj["splits"]

    result = {}
    for split in ("train", "validation", "test"):
        value = obj.get(split) if isinstance(obj, dict) else None
        if value is None and isinstance(obj, dict):
            value = obj.get(f"{split}_ids")
        if isinstance(value, dict):
            value = value.get("ids") or value.get("material_ids")
        if not isinstance(value, list):
            raise ValueError(
                f"Split file must contain a list for '{split}' "
                f"(or '{split}_ids'); got {type(value).__name__}"
            )
        result[split] = [str(x) for x in value]

    all_ids = [x for values in result.values() for x in values]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Split file contains duplicate IDs within/across splits")
    return result


def read_dataset_texts(
    dataset_path: Path,
    id_field: str,
    text_field: str,
    limit: int = 0,
) -> Tuple[List[str], List[str]]:
    ids: List[str] = []
    texts: List[str] = []
    seen = set()
    start = time.time()

    LOGGER.info("Reading dataset records (streaming; NaN-compatible)...")
    with dataset_path.open("rb") as raw:
        reader = NonFiniteSanitizingReader(raw)
        for row_idx, record in enumerate(ijson.items(reader, "item")):
            if not isinstance(record, dict):
                raise ValueError(f"Record {row_idx} is not a JSON object")

            material_id = record.get(id_field)
            text = record.get(text_field)

            if material_id is None:
                raise ValueError(f"Record {row_idx} has no '{id_field}'")
            material_id = str(material_id)

            if material_id in seen:
                raise ValueError(f"Duplicate dataset ID: {material_id}")
            seen.add(material_id)

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Record {row_idx} ({material_id}) has empty/non-string "
                    f"'{text_field}'. Refusing to silently create a partial cache."
                )

            ids.append(material_id)
            texts.append(text.strip())

            if len(ids) % 5000 == 0:
                elapsed = max(time.time() - start, 1e-6)
                LOGGER.info(
                    "Read %s records | %.1f records/s",
                    f"{len(ids):,}",
                    len(ids) / elapsed,
                )
            if limit > 0 and len(ids) >= limit:
                LOGGER.warning("Smoke-test limit reached: %d records", limit)
                break

    if not ids:
        raise RuntimeError("No records were read from the dataset")

    LOGGER.info("Dataset records loaded: %s", f"{len(ids):,}")
    return ids, texts


def build_split_indices(
    ids: List[str],
    split_ids: Dict[str, List[str]],
    strict: bool,
) -> Dict[str, List[int]]:
    row_by_id = {material_id: i for i, material_id in enumerate(ids)}
    split_indices: Dict[str, List[int]] = {}
    split_union = set()

    for split, values in split_ids.items():
        split_union.update(values)
        missing = [x for x in values if x not in row_by_id]
        if missing and strict:
            raise ValueError(
                f"{split}: {len(missing)} split IDs absent from dataset; "
                f"examples={missing[:10]}"
            )
        split_indices[split] = [
            row_by_id[x] for x in values if x in row_by_id
        ]

    if strict:
        dataset_ids = set(ids)
        extra = dataset_ids - split_union
        if extra:
            raise ValueError(
                f"{len(extra)} dataset IDs are not present in the split file; "
                f"examples={sorted(extra)[:10]}"
            )
        expected = {k: len(v) for k, v in split_ids.items()}
        actual = {k: len(v) for k, v in split_indices.items()}
        if expected != actual:
            raise ValueError(f"Split counts mismatch: expected={expected}, actual={actual}")

    return split_indices


def choose_compute_dtype(name: str, device: torch.device):
    if name == "fp32":
        return torch.float32
    if name == "fp16":
        if device.type != "cuda":
            raise ValueError("--compute-dtype fp16 requires CUDA")
        return torch.float16
    if name == "bf16":
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise ValueError("--compute-dtype bf16 requires CUDA BF16 support")
        return torch.bfloat16

    # auto
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def atomic_json_dump(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Precompute aligned ModernBERT mean-pooled vectors for MEGNet Robocrys text."
    )
    parser.add_argument(
        "--dataset",
        default="data/megnet_robocrys_relaxed_v1/megnet_with_robocrys_relaxed.json",
    )
    parser.add_argument(
        "--split-file",
        default="data/megnet_robocrys_relaxed_v1/actual_split_ids_matched.json",
    )
    parser.add_argument("--model-path", default="/root/models/ModernBERT-base")
    parser.add_argument("--output-dir", default="data/text_cache")
    parser.add_argument("--prefix", default="megnet_relaxed_modernbert_meanpool_fp16")
    parser.add_argument("--id-field", default="id")
    parser.add_argument("--text-field", default="description")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument(
        "--compute-dtype",
        default="auto",
        choices=("auto", "fp16", "bf16", "fp32"),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Smoke test only. 0 means process the full dataset.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly overwrite outputs with the same prefix.",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="Skip the full dataset SHA256 pass.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    dataset_path = Path(args.dataset).expanduser().resolve()
    split_path = Path(args.split_file).expanduser().resolve()
    model_path = Path(args.model_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_path.is_file():
        raise FileNotFoundError(dataset_path)
    if not split_path.is_file():
        raise FileNotFoundError(split_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Local model path does not exist: {model_path}. "
            "This script intentionally does not download models."
        )

    cache_path = output_dir / f"{args.prefix}.npy"
    ids_path = output_dir / f"{args.prefix}_ids.json"
    split_indices_path = output_dir / f"{args.prefix}_split_indices.json"
    manifest_path = output_dir / f"{args.prefix}_manifest.json"
    outputs = [cache_path, ids_path, split_indices_path, manifest_path]

    existing = [str(p) for p in outputs if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Output(s) already exist; choose a new --prefix or pass --overwrite:\n"
            + "\n".join(existing)
        )

    if args.batch_size < 1 or args.max_length < 8:
        raise ValueError("batch-size must be >=1 and max-length must be >=8")

    LOGGER.info("=" * 78)
    LOGGER.info("MEGNet ROB OCRYS TEXT CACHE PRECOMPUTATION")
    LOGGER.info("Dataset: %s", dataset_path)
    LOGGER.info("Split file: %s", split_path)
    LOGGER.info("Model: %s", model_path)
    LOGGER.info("Output prefix: %s", args.prefix)
    LOGGER.info("Fields: id=%s text=%s", args.id_field, args.text_field)
    LOGGER.info("Pooling: masked mean | max_length=%d", args.max_length)
    LOGGER.info("Batch size: %d | device=%s", args.batch_size, args.device)
    LOGGER.info("=" * 78)

    dataset_hash = None
    if not args.no_hash:
        LOGGER.info("Computing dataset SHA256...")
        dataset_hash = sha256_file(dataset_path)
        LOGGER.info("Dataset SHA256: %s", dataset_hash)

    split_ids = load_split_ids(split_path)
    LOGGER.info(
        "Split IDs: train=%s validation=%s test=%s",
        f"{len(split_ids['train']):,}",
        f"{len(split_ids['validation']):,}",
        f"{len(split_ids['test']):,}",
    )

    ids, texts = read_dataset_texts(
        dataset_path,
        id_field=args.id_field,
        text_field=args.text_field,
        limit=args.limit,
    )
    strict_split_check = args.limit == 0
    split_indices = build_split_indices(ids, split_ids, strict=strict_split_check)

    if args.limit > 0:
        LOGGER.warning(
            "Smoke-test cache only: split indices are partial; do NOT use this "
            "cache for formal training."
        )

    device = torch.device(
        "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    compute_dtype = choose_compute_dtype(args.compute_dtype, device)
    LOGGER.info("Resolved device=%s compute_dtype=%s", device, compute_dtype)

    LOGGER.info("Loading local tokenizer and ModernBERT model...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModel.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=compute_dtype,
    )
    model.to(device)
    model.eval()

    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(model.config, "dim", None)
    if hidden_size is None:
        raise ValueError("Cannot infer hidden size from model.config")

    tmp_cache_path = cache_path.with_suffix(cache_path.suffix + ".partial")
    if tmp_cache_path.exists():
        tmp_cache_path.unlink()

    matrix = np.lib.format.open_memmap(
        tmp_cache_path,
        mode="w+",
        dtype=np.float16,
        shape=(len(texts), int(hidden_size)),
    )

    start = time.time()
    truncated_to_limit = 0

    with torch.inference_mode():
        for start_idx in range(0, len(texts), args.batch_size):
            end_idx = min(start_idx + args.batch_size, len(texts))
            batch_texts = texts[start_idx:end_idx]

            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            model_inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }

            outputs_obj = model(**model_inputs)
            hidden = outputs_obj.last_hidden_state.float()
            mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

            matrix[start_idx:end_idx] = (
                pooled.detach().cpu().numpy().astype(np.float16, copy=False)
            )

            if int(attention_mask.sum(dim=1).max().item()) >= args.max_length:
                truncated_to_limit += int(
                    (attention_mask.sum(dim=1) >= args.max_length).sum().item()
                )

            if end_idx % max(args.batch_size * 100, 1) == 0 or end_idx == len(texts):
                elapsed = max(time.time() - start, 1e-6)
                rate = end_idx / elapsed
                LOGGER.info(
                    "Encoded %s/%s | %.1f records/s | elapsed=%.1fs",
                    f"{end_idx:,}",
                    f"{len(texts):,}",
                    rate,
                    elapsed,
                )

    matrix.flush()
    del matrix
    os.replace(tmp_cache_path, cache_path)

    atomic_json_dump(ids, ids_path)
    atomic_json_dump(split_indices, split_indices_path)

    elapsed = time.time() - start
    manifest = {
        "script_version": "1.0.0",
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_hash,
        "split_file": str(split_path),
        "model_path": str(model_path),
        "model_config_name_or_path": getattr(model.config, "_name_or_path", None),
        "model_hidden_size": int(hidden_size),
        "id_field": args.id_field,
        "text_field": args.text_field,
        "pooling": "masked_mean",
        "normalization": "none",
        "max_length": int(args.max_length),
        "batch_size": int(args.batch_size),
        "compute_dtype": str(compute_dtype),
        "cache_dtype": "float16",
        "cache_shape": [len(ids), int(hidden_size)],
        "record_count": len(ids),
        "split_counts_in_cache": {
            k: len(v) for k, v in split_indices.items()
        },
        "smoke_test_limit": int(args.limit),
        "is_formal_cache": args.limit == 0,
        "rows_at_or_over_max_length": truncated_to_limit,
        "elapsed_seconds": round(elapsed, 3),
        "outputs": {
            "features": str(cache_path),
            "ids": str(ids_path),
            "split_indices": str(split_indices_path),
        },
    }
    atomic_json_dump(manifest, manifest_path)

    LOGGER.info("=" * 78)
    LOGGER.info("TEXT CACHE PRECOMPUTATION FINISHED")
    LOGGER.info("Cache: %s", cache_path)
    LOGGER.info("Shape: (%s, %s) dtype=float16", f"{len(ids):,}", hidden_size)
    LOGGER.info("IDs: %s", ids_path)
    LOGGER.info("Split indices: %s", split_indices_path)
    LOGGER.info("Manifest: %s", manifest_path)
    LOGGER.info(
        "Split counts: train=%s validation=%s test=%s",
        f"{len(split_indices['train']):,}",
        f"{len(split_indices['validation']):,}",
        f"{len(split_indices['test']):,}",
    )
    LOGGER.info("Elapsed: %.1fs", elapsed)
    LOGGER.info("=" * 78)


if __name__ == "__main__":
    main()
