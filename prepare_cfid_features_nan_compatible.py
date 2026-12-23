#!/usr/bin/env python3
"""
Prepare the non-chemical 1,119-dimensional CFID features from MEGNet.

This script:
  1. Reads data/megnet.json one record at a time with a streaming JSON decoder.
  2. Removes the first 438 CFID dimensions (Mean Chemical).
  3. Preserves the remaining 1,119 dimensions in the original MEGNet row order.
  4. Aligns MEGNet IDs with an existing train/validation/test ID split.
  5. Fits feature standardization statistics on TRAIN ONLY.
  6. Writes raw and standardized feature matrices plus IDs, split indices,
     scaler parameters, and a provenance manifest.

It never edits megnet.json or any existing experiment files. By default it
refuses to overwrite any output file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

def iter_json_array(path: Path, chunk_size: int = 8 * 1024 * 1024):
    """
    Stream a top-level JSON array one record at a time.

    Python's JSON decoder accepts the non-standard NaN/Infinity constants
    commonly present in MEGNet exports, while retaining bounded memory use.
    It does not modify the source file.
    """
    decoder = json.JSONDecoder()

    with path.open("r", encoding="utf-8") as handle:
        buffer = ""
        position = 0
        eof = False

        def read_more():
            nonlocal buffer, position, eof
            if eof:
                return False
            if position:
                buffer = buffer[position:]
                position = 0
            chunk = handle.read(chunk_size)
            if chunk == "":
                eof = True
                return False
            buffer += chunk
            return True

        def skip_whitespace():
            nonlocal position
            while True:
                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if position < len(buffer) or eof:
                    return
                read_more()

        read_more()
        skip_whitespace()

        if position >= len(buffer) or buffer[position] != "[":
            raise ValueError(
                f"Expected a top-level JSON array in {path}; "
                "this parser expects the same array layout as the original script."
            )
        position += 1

        while True:
            skip_whitespace()

            if position >= len(buffer):
                if eof:
                    raise ValueError("Unexpected end of file inside the top-level JSON array.")
                read_more()
                continue

            if buffer[position] == "]":
                position += 1
                break

            # raw_decode handles NaN, Infinity and -Infinity as Python floats.
            while True:
                try:
                    record, end_position = decoder.raw_decode(buffer, position)
                    position = end_position
                    break
                except json.JSONDecodeError:
                    if eof:
                        excerpt = buffer[max(0, position - 120):position + 240]
                        raise ValueError(
                            f"Invalid or incomplete JSON near character {position}: {excerpt!r}"
                        )
                    read_more()

            yield record

            skip_whitespace()
            while position >= len(buffer) and not eof:
                read_more()
                skip_whitespace()

            if position >= len(buffer):
                raise ValueError("Unexpected end of file after a JSON array element.")

            if buffer[position] == ",":
                position += 1
                continue
            if buffer[position] == "]":
                position += 1
                break
            raise ValueError(
                f"Expected ',' or ']' after JSON array element near character {position}; "
                f"found {buffer[position:position + 40]!r}"
            )

        # Reject non-whitespace trailing content.
        skip_whitespace()
        while not eof:
            if position < len(buffer):
                break
            read_more()
            skip_whitespace()
        if position < len(buffer):
            raise ValueError("Unexpected non-whitespace content after the top-level JSON array.")


SCRIPT_VERSION = "1.0.0"
EXPECTED_INPUT_DIM = 1557
DROP_START = 0
DROP_END = 438
OUTPUT_DIM = EXPECTED_INPUT_DIM - (DROP_END - DROP_START)

# The seven retained CFID blocks and their positions in the ORIGINAL 1557-D vector.
FEATURE_BLOCKS = [
    {"name": "cell_size", "original_start": 438, "original_end": 442, "dim": 4},
    {"name": "mean_radial_charge", "original_start": 442, "original_end": 820, "dim": 378},
    {"name": "rdf", "original_start": 820, "original_end": 920, "dim": 100},
    {"name": "adf_a", "original_start": 920, "original_end": 1099, "dim": 179},
    {"name": "adf_b", "original_start": 1099, "original_end": 1278, "dim": 179},
    {"name": "ddf", "original_start": 1278, "original_end": 1457, "dim": 179},
    {"name": "nearest_neighbor", "original_start": 1457, "original_end": 1557, "dim": 100},
]


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_split_ids(path: Path) -> dict[str, list[str]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError(f"Split file must contain a JSON object: {path}")

    aliases = {
        "train": ("train", "train_ids"),
        "validation": ("validation", "val", "valid", "validation_ids", "val_ids"),
        "test": ("test", "test_ids"),
    }
    result: dict[str, list[str]] = {}

    for canonical, candidates in aliases.items():
        found = None
        for key in candidates:
            value = payload.get(key)
            if isinstance(value, list):
                found = value
                break
        if found is None:
            raise ValueError(
                f"Cannot find the '{canonical}' ID list in {path}. "
                f"Accepted keys: {candidates}"
            )
        result[canonical] = [str(item) for item in found]

    for name, values in result.items():
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate IDs found in split '{name}'.")

    sets = {name: set(values) for name, values in result.items()}
    if sets["train"] & sets["validation"]:
        raise ValueError("Train and validation splits overlap.")
    if sets["train"] & sets["test"]:
        raise ValueError("Train and test splits overlap.")
    if sets["validation"] & sets["test"]:
        raise ValueError("Validation and test splits overlap.")

    return result


def scan_dataset(path: Path, id_field: str, desc_field: str) -> list[str]:
    logging.info("Pass 1/2: scanning MEGNet records and validating IDs/CFID lengths...")
    ids: list[str] = []
    seen: set[str] = set()
    count = 0
    start = time.perf_counter()

    for record in iter_json_array(path):
        count += 1
        if not isinstance(record, dict):
            raise ValueError(f"Record {count - 1} is not a JSON object.")

        raw_id = record.get(id_field)
        if raw_id is None:
            raise ValueError(f"Record {count - 1} has no '{id_field}' field.")
        material_id = str(raw_id)
        if material_id in seen:
            raise ValueError(f"Duplicate MEGNet ID: {material_id}")
        seen.add(material_id)

        desc = record.get(desc_field)
        if not isinstance(desc, list):
            raise ValueError(
                f"Record {count - 1} ({material_id}) has no list field '{desc_field}'."
            )
        if len(desc) != EXPECTED_INPUT_DIM:
            raise ValueError(
                f"Record {count - 1} ({material_id}) has desc length {len(desc)}; "
                f"expected {EXPECTED_INPUT_DIM}."
            )

        ids.append(material_id)
        if count % 5000 == 0:
            elapsed = time.perf_counter() - start
            logging.info("Scanned %d records | %.1f records/s", count, count / max(elapsed, 1e-9))

    if not ids:
        raise ValueError(f"No records found in {path}")

    logging.info(
        "Dataset scan complete: %d records | %.1fs",
        len(ids),
        time.perf_counter() - start,
    )
    return ids


def ensure_output_policy(paths: list[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "Refusing to overwrite existing outputs. Existing files:\n"
            f"{formatted}\nUse --overwrite only if you intentionally want to replace them."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract non-chemical 1,119-D CFID features from megnet.json."
    )
    parser.add_argument("--megnet", default="data/megnet.json")
    parser.add_argument(
        "--split-file",
        default="data/dataset_splits/actual_split_ids.json",
        help="Existing MEGNet split file containing train/validation/test ID lists.",
    )
    parser.add_argument("--output-dir", default="data/cfid")
    parser.add_argument("--prefix", default="megnet_cfid_nonchemical_1119")
    parser.add_argument("--id-field", default="id")
    parser.add_argument("--desc-field", default="desc")
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument(
        "--nan-policy",
        choices=("error", "train_median"),
        default="error",
        help=(
            "How to handle NaN/Inf descriptor values. 'error' stops and reports them. "
            "'train_median' imputes using per-feature medians computed from TRAIN only."
        ),
    )
    parser.add_argument("--std-eps", type=float, default=1e-8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    setup_logging()

    megnet_path = Path(args.megnet).resolve()
    split_path = Path(args.split_file).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not megnet_path.is_file():
        raise FileNotFoundError(megnet_path)
    if not split_path.is_file():
        raise FileNotFoundError(split_path)
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive.")

    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "raw": output_dir / f"{args.prefix}_raw.npy",
        "standardized": output_dir / f"{args.prefix}_standardized.npy",
        "ids": output_dir / f"{args.prefix}_ids.json",
        "split_indices": output_dir / f"{args.prefix}_split_indices.json",
        "scaler": output_dir / f"{args.prefix}_scaler.npz",
        "manifest": output_dir / f"{args.prefix}_manifest.json",
    }
    ensure_output_policy(list(paths.values()), args.overwrite)

    logging.info("=" * 78)
    logging.info("MEGNet CFID NON-CHEMICAL FEATURE PREPARATION")
    logging.info("Script version: %s", SCRIPT_VERSION)
    logging.info("MEGNet: %s", megnet_path)
    logging.info("Split file: %s", split_path)
    logging.info("Output directory: %s", output_dir)
    logging.info("Original CFID dimension: %d", EXPECTED_INPUT_DIM)
    logging.info("Removed dimensions: [%d:%d] (Mean Chemical)", DROP_START, DROP_END)
    logging.info("Retained dimensions: [%d:%d] = %d", DROP_END, EXPECTED_INPUT_DIM, OUTPUT_DIM)
    logging.info("NaN/Inf policy: %s", args.nan_policy)
    logging.info("=" * 78)

    logging.info("Loading split IDs...")
    split_ids = load_split_ids(split_path)
    logging.info(
        "Split sizes: train=%d validation=%d test=%d",
        len(split_ids["train"]),
        len(split_ids["validation"]),
        len(split_ids["test"]),
    )

    dataset_ids = scan_dataset(megnet_path, args.id_field, args.desc_field)
    id_to_row = {material_id: index for index, material_id in enumerate(dataset_ids)}

    missing_by_split = {
        name: [material_id for material_id in values if material_id not in id_to_row]
        for name, values in split_ids.items()
    }
    missing_total = sum(len(values) for values in missing_by_split.values())
    if missing_total:
        preview = {
            key: value[:10]
            for key, value in missing_by_split.items()
            if value
        }
        raise ValueError(
            f"{missing_total} split IDs are absent from MEGNet. Examples: {preview}"
        )

    split_indices = {
        name: [id_to_row[material_id] for material_id in values]
        for name, values in split_ids.items()
    }
    train_indices = np.asarray(split_indices["train"], dtype=np.int64)
    if len(train_indices) == 0:
        raise ValueError("Training split is empty.")

    n_records = len(dataset_ids)
    raw = np.lib.format.open_memmap(
        paths["raw"], mode="w+", dtype=np.float32, shape=(n_records, OUTPUT_DIM)
    )

    logging.info("Pass 2/2: writing raw 1,119-D feature matrix...")
    start = time.perf_counter()
    written = 0
    for row, record in enumerate(iter_json_array(megnet_path)):
        try:
            values = np.asarray(record[args.desc_field][DROP_END:], dtype=np.float32)
        except Exception as exc:
            raise ValueError(
                f"Cannot convert desc to float32 at row {row}, ID={dataset_ids[row]}"
            ) from exc

        if values.shape != (OUTPUT_DIM,):
            raise ValueError(
                f"Unexpected retained feature shape at row {row}: {values.shape}"
            )
        raw[row] = values
        written += 1

        if written % 5000 == 0:
            elapsed = time.perf_counter() - start
            logging.info(
                "Feature rows written: %d / %d | %.1f rows/s",
                written,
                n_records,
                written / max(elapsed, 1e-9),
            )

    raw.flush()
    if written != n_records:
        raise RuntimeError(f"Expected {n_records} rows but wrote {written}.")

    logging.info("Raw feature matrix saved: %s", paths["raw"])

    # Count non-finite values without loading the full matrix into RAM.
    nonfinite_total = 0
    nonfinite_per_feature = np.zeros(OUTPUT_DIM, dtype=np.int64)
    for start_row in range(0, n_records, args.chunk_size):
        end_row = min(start_row + args.chunk_size, n_records)
        block = np.asarray(raw[start_row:end_row])
        bad = ~np.isfinite(block)
        nonfinite_total += int(bad.sum())
        nonfinite_per_feature += bad.sum(axis=0)

    bad_features = np.flatnonzero(nonfinite_per_feature)
    logging.info("Non-finite descriptor values: %d", nonfinite_total)
    if len(bad_features):
        logging.warning(
            "Features containing NaN/Inf (new 0-based indices): %s",
            bad_features[:50].tolist(),
        )

    if nonfinite_total and args.nan_policy == "error":
        raise ValueError(
            f"Found {nonfinite_total} NaN/Inf values in the retained CFID matrix. "
            "Raw features were saved for inspection. Review the report, then rerun "
            "with --nan-policy train_median if train-only median imputation is acceptable."
        )

    # Train-only median imputation. The raw matrix remains unchanged.
    medians = np.zeros(OUTPUT_DIM, dtype=np.float64)
    if nonfinite_total:
        logging.info("Computing per-feature medians from TRAIN split only...")
        train_raw = np.asarray(raw[train_indices], dtype=np.float32)
        train_finite = np.where(np.isfinite(train_raw), train_raw, np.nan)
        with np.errstate(all="ignore"):
            medians = np.nanmedian(train_finite, axis=0)
        all_nan = ~np.isfinite(medians)
        if np.any(all_nan):
            indices = np.flatnonzero(all_nan).tolist()
            raise ValueError(
                "At least one retained feature is entirely non-finite in TRAIN. "
                f"Cannot impute feature indices: {indices[:50]}"
            )
        del train_raw, train_finite
    else:
        medians[:] = 0.0

    # Compute train-only mean/std after applying the train-only imputation values.
    logging.info("Computing standardization statistics from TRAIN split only...")
    train_mask = np.zeros(n_records, dtype=bool)
    train_mask[train_indices] = True
    sums = np.zeros(OUTPUT_DIM, dtype=np.float64)
    sums_sq = np.zeros(OUTPUT_DIM, dtype=np.float64)
    n_train_seen = 0

    for start_row in range(0, n_records, args.chunk_size):
        end_row = min(start_row + args.chunk_size, n_records)
        block = np.asarray(raw[start_row:end_row], dtype=np.float32).copy()
        bad_rows, bad_cols = np.where(~np.isfinite(block))
        if len(bad_rows):
            block[bad_rows, bad_cols] = medians[bad_cols]

        local_train_mask = train_mask[start_row:end_row]
        if np.any(local_train_mask):
            train_block = block[local_train_mask].astype(np.float64, copy=False)
            sums += train_block.sum(axis=0)
            sums_sq += np.square(train_block).sum(axis=0)
            n_train_seen += train_block.shape[0]

    if n_train_seen != len(train_indices):
        raise RuntimeError(
            f"Train rows counted during scaler fitting ({n_train_seen}) "
            f"do not match split ({len(train_indices)})."
        )

    mean = sums / n_train_seen
    variance = np.maximum(sums_sq / n_train_seen - np.square(mean), 0.0)
    std = np.sqrt(variance)
    constant_features = std < args.std_eps
    std[constant_features] = 1.0

    logging.info(
        "Scaler fitted: train_rows=%d | constant/near-constant features=%d",
        n_train_seen,
        int(constant_features.sum()),
    )

    standardized = np.lib.format.open_memmap(
        paths["standardized"],
        mode="w+",
        dtype=np.float32,
        shape=(n_records, OUTPUT_DIM),
    )

    logging.info("Writing standardized feature matrix...")
    for start_row in range(0, n_records, args.chunk_size):
        end_row = min(start_row + args.chunk_size, n_records)
        block = np.asarray(raw[start_row:end_row], dtype=np.float32).copy()
        bad_rows, bad_cols = np.where(~np.isfinite(block))
        if len(bad_rows):
            block[bad_rows, bad_cols] = medians[bad_cols]
        block -= mean.astype(np.float32)
        block /= std.astype(np.float32)
        standardized[start_row:end_row] = block

        if end_row % 10000 < args.chunk_size or end_row == n_records:
            logging.info("Standardized rows written: %d / %d", end_row, n_records)

    standardized.flush()

    logging.info("Saving ID and split-index manifests...")
    with paths["ids"].open("w", encoding="utf-8") as handle:
        json.dump(dataset_ids, handle, ensure_ascii=False, indent=2)

    with paths["split_indices"].open("w", encoding="utf-8") as handle:
        json.dump(split_indices, handle, ensure_ascii=False, indent=2)

    np.savez_compressed(
        paths["scaler"],
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        train_median=medians.astype(np.float32),
        nonfinite_per_feature=nonfinite_per_feature,
        constant_feature_mask=constant_features,
        train_indices=train_indices,
    )

    manifest: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "dataset": str(megnet_path),
        "dataset_sha256": sha256_file(megnet_path),
        "split_file": str(split_path),
        "split_sha256": sha256_file(split_path),
        "id_field": args.id_field,
        "descriptor_field": args.desc_field,
        "original_dimension": EXPECTED_INPUT_DIM,
        "removed_feature_slice": [DROP_START, DROP_END],
        "removed_feature_group": "mean_chemical",
        "retained_feature_slice": [DROP_END, EXPECTED_INPUT_DIM],
        "retained_dimension": OUTPUT_DIM,
        "feature_blocks": FEATURE_BLOCKS,
        "record_count": n_records,
        "split_counts": {
            name: len(values) for name, values in split_indices.items()
        },
        "row_order": "identical to megnet.json record order",
        "standardization": {
            "method": "z_score",
            "fit_split": "train_only",
            "std_epsilon": args.std_eps,
            "nan_policy": args.nan_policy,
            "nonfinite_total": nonfinite_total,
            "nonfinite_feature_count": int(len(bad_features)),
            "constant_feature_count": int(constant_features.sum()),
        },
        "outputs": {key: str(value) for key, value in paths.items()},
    }
    with paths["manifest"].open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    logging.info("=" * 78)
    logging.info("CFID FEATURE PREPARATION FINISHED")
    logging.info("Records: %d | feature dimension: %d", n_records, OUTPUT_DIM)
    logging.info(
        "Splits: train=%d validation=%d test=%d",
        len(split_indices["train"]),
        len(split_indices["validation"]),
        len(split_indices["test"]),
    )
    logging.info("Raw matrix: %s", paths["raw"])
    logging.info("Standardized matrix: %s", paths["standardized"])
    logging.info("IDs: %s", paths["ids"])
    logging.info("Scaler: %s", paths["scaler"])
    logging.info("Split indices: %s", paths["split_indices"])
    logging.info("Manifest: %s", paths["manifest"])
    logging.info("Original megnet.json was not modified.")
    logging.info("=" * 78)


if __name__ == "__main__":
    main()
