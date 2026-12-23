#!/usr/bin/env python3
"""Verify MEGNet IDs, fixed split indices, and CFID row alignment.

The verifier checks:
  1. unique CFID row IDs and unique/disjoint Train/Validation/Test IDs;
  2. exact coverage of the canonical 60k/5k/4239 split;
  3. saved split-index arrays equal ID->row indices derived from cfid_ids.json;
  4. manifest and split SHA256 values;
  5. optionally, streamed MEGNet JSON record order equals CFID row order;
  6. optionally, the standardized feature matrix has shape [69239,1119] and
     contains only finite floating-point values.

No crystal graphs are built and no GPU is required.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = next(
    (candidate for candidate in (PACKAGE_ROOT, *PACKAGE_ROOT.parents)
     if (candidate / "data.py").is_file()),
    PACKAGE_ROOT,
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPECTED_COUNTS = {"train": 60000, "validation": 5000, "test": 4239}


def load_root_data_module():
    path = PROJECT_ROOT / "data.py"
    if not path.is_file():
        raise FileNotFoundError(f"Expected root data.py at {path}")
    spec = importlib.util.spec_from_file_location("_cfid_verify_data", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def parse_args():
    p = argparse.ArgumentParser("Verify MEGNet-CFID row alignment")
    p.add_argument("--data_path", default="./data/megnet.json")
    p.add_argument("--split_file", default="./data/dataset_splits/actual_split_ids.json")
    p.add_argument("--cfid_ids", default="./data/cfid/megnet_cfid_nonchemical_1119_v2_ids.json")
    p.add_argument("--cfid_split_indices", default="./data/cfid/megnet_cfid_nonchemical_1119_v2_split_indices.json")
    p.add_argument("--cfid_manifest", default="./data/cfid/megnet_cfid_nonchemical_1119_v2_manifest.json")
    p.add_argument("--cfid_features", default="",
                   help="Optional standardized .npy matrix; if supplied, shape and finiteness are checked")
    p.add_argument("--output", default="./runs_cfid/cfid_alignment_report.json")
    p.add_argument("--skip_dataset_scan", action="store_true",
                   help="Skip streamed record-ID/order verification against megnet.json")
    p.add_argument("--skip_data_hash_check", action="store_true")
    p.add_argument("--allow_data_hash_mismatch", action="store_true")
    p.add_argument("--skip_feature_finite_check", action="store_true")
    return p.parse_args()


def load_split_ids(path: Path):
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    aliases = {
        "train": ("train", "id_train"),
        "validation": ("validation", "val", "id_validation", "id_val"),
        "test": ("test", "id_test"),
    }
    splits = {}
    for name, candidates in aliases.items():
        key = next((candidate for candidate in candidates if candidate in raw), None)
        if key is None:
            raise KeyError(f"Missing split key for {name}; tried {candidates}")
        values = raw[key]
        if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
            raise TypeError(f"Split {name} must be a list of string IDs")
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate IDs in {name} split")
        splits[name] = values
    return splits


def scan_megnet_ids(data_path: Path):
    data_module = load_root_data_module()
    ordered_ids = []
    seen = set()
    with data_path.open("r", encoding="utf-8") as source:
        for row, item in enumerate(data_module._iter_records(source)):
            material_id = item.get("id") or item.get("mp_id") or item.get("material_id")
            if not isinstance(material_id, str):
                raise ValueError(f"Record {row} has no string id/mp_id/material_id")
            if material_id in seen:
                raise ValueError(f"Duplicate MEGNet ID: {material_id}")
            seen.add(material_id)
            ordered_ids.append(material_id)
    return ordered_ids


def main():
    args = parse_args()
    data_path = Path(args.data_path).expanduser().resolve()
    split_path = Path(args.split_file).expanduser().resolve()
    ids_path = Path(args.cfid_ids).expanduser().resolve()
    indices_path = Path(args.cfid_split_indices).expanduser().resolve()
    manifest_path = Path(args.cfid_manifest).expanduser().resolve()
    for path in (split_path, ids_path, indices_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.skip_dataset_scan and not data_path.is_file():
        raise FileNotFoundError(data_path)

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    with ids_path.open("r", encoding="utf-8") as f:
        cfid_ids = json.load(f)
    with indices_path.open("r", encoding="utf-8") as f:
        saved_indices = json.load(f)
    splits = load_split_ids(split_path)

    if len(cfid_ids) != len(set(cfid_ids)):
        raise ValueError("CFID IDs file contains duplicates")
    if manifest.get("original_dimension") != 1557 or manifest.get("retained_dimension") != 1119:
        raise ValueError("Unexpected CFID dimensions in manifest")
    if manifest.get("removed_feature_group") != "mean_chemical":
        raise ValueError("Expected removed_feature_group='mean_chemical'")
    if manifest.get("removed_feature_slice") != [0, 438] or manifest.get("retained_feature_slice") != [438, 1557]:
        raise ValueError("Unexpected CFID feature slices")
    standardization = manifest.get("standardization", {})
    if standardization.get("method") != "z_score" or standardization.get("fit_split") != "train_only":
        raise ValueError("Expected train-only z-score standardization")

    counts = {name: len(splits[name]) for name in EXPECTED_COUNTS}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Noncanonical split counts: {counts}")
    split_sets = {name: set(ids) for name, ids in splits.items()}
    if (split_sets["train"] & split_sets["validation"] or
        split_sets["train"] & split_sets["test"] or
        split_sets["validation"] & split_sets["test"]):
        raise ValueError("Train/Validation/Test splits overlap")

    cfid_set = set(cfid_ids)
    split_union = set().union(*split_sets.values())
    if split_union != cfid_set:
        raise ValueError(
            f"Split/CFID coverage mismatch: missing_from_cfid={len(split_union-cfid_set)}, "
            f"extra_in_cfid={len(cfid_set-split_union)}"
        )

    id_to_row = {material_id: row for row, material_id in enumerate(cfid_ids)}
    derived_indices = {
        name: [id_to_row[material_id] for material_id in splits[name]]
        for name in EXPECTED_COUNTS
    }
    for name in EXPECTED_COUNTS:
        if saved_indices.get(name) != derived_indices[name]:
            raise ValueError(f"Saved {name} split indices do not match the ID-derived rows")

    split_hash = sha256_file(split_path)
    if manifest.get("split_sha256") and split_hash != manifest["split_sha256"]:
        raise ValueError(
            f"Split SHA256 mismatch: manifest={manifest['split_sha256']}, actual={split_hash}"
        )

    dataset_hash = None
    if not args.skip_data_hash_check:
        if not data_path.is_file():
            raise FileNotFoundError(data_path)
        dataset_hash = sha256_file(data_path)
        expected_hash = manifest.get("dataset_sha256")
        if expected_hash and dataset_hash != expected_hash and not args.allow_data_hash_mismatch:
            raise ValueError(
                f"MEGNet SHA256 mismatch: manifest={expected_hash}, actual={dataset_hash}"
            )

    dataset_scan = {"performed": False}
    if not args.skip_dataset_scan:
        ordered_dataset_ids = scan_megnet_ids(data_path)
        if len(ordered_dataset_ids) != len(cfid_ids):
            raise ValueError(
                f"MEGNet record count {len(ordered_dataset_ids)} != CFID row count {len(cfid_ids)}"
            )
        if ordered_dataset_ids != cfid_ids:
            mismatch = next(
                (i for i, (a, b) in enumerate(zip(ordered_dataset_ids, cfid_ids)) if a != b),
                None,
            )
            raise ValueError(
                "CFID IDs are not in the same order as megnet.json records; "
                f"first mismatch row={mismatch}, dataset_id={ordered_dataset_ids[mismatch] if mismatch is not None else None}, "
                f"cfid_id={cfid_ids[mismatch] if mismatch is not None else None}"
            )
        dataset_scan = {
            "performed": True,
            "record_count": len(ordered_dataset_ids),
            "row_order_matches_cfid_ids": True,
        }

    feature_report = {"checked": False}
    if args.cfid_features:
        feature_path = Path(args.cfid_features).expanduser().resolve()
        if not feature_path.is_file():
            raise FileNotFoundError(feature_path)
        features = np.load(feature_path, mmap_mode="r")
        expected_shape = (len(cfid_ids), 1119)
        if tuple(features.shape) != expected_shape:
            raise ValueError(f"Feature matrix shape {tuple(features.shape)} != {expected_shape}")
        if not np.issubdtype(features.dtype, np.floating):
            raise TypeError(f"Feature matrix dtype must be floating point, got {features.dtype}")
        if not args.skip_feature_finite_check:
            for start in range(0, features.shape[0], 4096):
                block = np.asarray(features[start:start + 4096])
                if not np.isfinite(block).all():
                    raise ValueError(f"Non-finite CFID values found in rows {start}:{start + len(block)}")
        feature_report = {
            "checked": True,
            "path": str(feature_path),
            "shape": list(features.shape),
            "dtype": str(features.dtype),
            "finite_scan": not args.skip_feature_finite_check,
        }

    report = {
        "status": "passed",
        "dataset_path": str(data_path),
        "dataset_sha256": dataset_hash,
        "split_path": str(split_path),
        "split_sha256": split_hash,
        "cfid_ids_path": str(ids_path),
        "cfid_split_indices_path": str(indices_path),
        "cfid_manifest_path": str(manifest_path),
        "cfid_count": len(cfid_ids),
        "cfid_dimension": 1119,
        "split_counts": counts,
        "split_ids_unique_and_disjoint": True,
        "split_union_equals_cfid_ids": True,
        "saved_split_indices_match_id_lookup": True,
        "dataset_row_order": dataset_scan,
        "feature_matrix": feature_report,
        "standardization": standardization,
        "feature_blocks": manifest.get("feature_blocks", []),
    }
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved verification report: {output_path}")


if __name__ == "__main__":
    main()
