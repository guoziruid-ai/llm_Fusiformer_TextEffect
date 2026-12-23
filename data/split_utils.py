"""Dataset validation and deterministic JARVIS split utilities."""
import hashlib
import json
import math
import random
from pathlib import Path


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def get_material_id(record):
    for key in ("mp_id", "id", "material_id"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def is_finite_number(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def load_valid_records(data_path, target="e_form", require_description=True):
    """Read a top-level JSON array and retain a consistent subset for all modes."""
    with Path(data_path).open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError("JARVIS dataset must be a top-level JSON array")

    records = {}
    filtered = {"missing_id": 0, "duplicate_id": 0, "missing_atoms": 0,
                "invalid_target": 0, "missing_description": 0}
    for row_no, item in enumerate(raw):
        if not isinstance(item, dict):
            filtered["missing_atoms"] += 1
            continue
        material_id = get_material_id(item)
        if material_id is None:
            filtered["missing_id"] += 1
            continue
        if material_id in records:
            filtered["duplicate_id"] += 1
            raise ValueError(f"Duplicate material ID {material_id!r} at row {row_no}")
        if not isinstance(item.get("atoms"), dict):
            filtered["missing_atoms"] += 1
            continue
        if not is_finite_number(item.get(target)):
            filtered["invalid_target"] += 1
            continue
        description = item.get("description")
        if require_description and (not isinstance(description, str) or not description.strip()):
            filtered["missing_description"] += 1
            continue
        item = dict(item)
        item["_material_id"] = material_id
        item["_target"] = float(item[target])
        item["_description"] = description if isinstance(description, str) else ""
        records[material_id] = item

    if not records:
        raise ValueError("No valid records remain after filtering")
    return records, filtered, len(raw)


def make_split_manifest(data_path, target="e_form", seed=42,
                        ratios=(0.8, 0.1, 0.1), require_description=True):
    if len(ratios) != 3 or any(float(x) <= 0 for x in ratios):
        raise ValueError("ratios must contain three positive values")
    if abs(sum(ratios) - 1.0) > 1e-8:
        raise ValueError("ratios must sum to 1.0")

    records, filtered, raw_count = load_valid_records(
        data_path, target=target, require_description=require_description
    )
    ids = list(records.keys())
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    n_test = n - n_train - n_val
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError(f"Split too small: n={n}, counts={(n_train, n_val, n_test)}")

    return {
        "format_version": 1,
        "dataset_file": str(Path(data_path).resolve()),
        "dataset_sha256": sha256_file(data_path),
        "target": target,
        "seed": int(seed),
        "ratios": [float(x) for x in ratios],
        "raw_count": raw_count,
        "valid_count": n,
        "filtered_counts": filtered,
        "train_ids": ids[:n_train],
        "val_ids": ids[n_train:n_train + n_val],
        "test_ids": ids[n_train + n_val:],
    }


def save_split_manifest(manifest, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return output_path
