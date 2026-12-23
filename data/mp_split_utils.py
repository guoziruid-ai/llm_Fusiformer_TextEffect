"""Streaming MP 2018.6.1 dataset validation and fingerprint utilities.

The MP text-effect dataset is a top-level JSON array.  ijson is used when
available so the 1+ GB JSON file is not first materialized as one giant list.
Only fields required by graph construction/training are retained.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterator


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_material_id(record):
    for key in ("mp_id", "id", "material_id"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _is_finite_number(value):
    if isinstance(value, bool) or value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _iter_json_array(path: Path) -> Iterator[dict]:
    """Yield top-level array objects, preferring streaming ijson."""
    try:
        import ijson
    except ImportError:
        # Fallback for small smoke-test files.  For the full MP JSON, install
        # ijson to avoid a large temporary in-memory list.
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, list):
            raise ValueError("MP dataset must be a top-level JSON array")
        yield from raw
        return

    with path.open("rb") as f:
        try:
            first = next(ijson.parse(f))
        except StopIteration as exc:
            raise ValueError("MP dataset is empty") from exc
        if first[0] != "" or first[1] != "start_array":
            raise ValueError("MP dataset must be a top-level JSON array")

    with path.open("rb") as f:
        yield from ijson.items(f, "item", use_float=True)


def load_valid_records(data_path, target="e_form", require_description=True,
                       include_atoms=True):
    """Return an ID-indexed record dictionary without loading a duplicate raw list.

    Args:
        include_atoms: False for text precomputation, which only needs IDs and
            descriptions. True for training, which also needs crystal structures.
    """
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"MP dataset not found: {path}")

    records = {}
    filtered = {
        "missing_id": 0,
        "duplicate_id": 0,
        "missing_atoms": 0,
        "invalid_target": 0,
        "missing_description": 0,
    }
    raw_count = 0

    for row_no, item in enumerate(_iter_json_array(path)):
        raw_count += 1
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

        atoms = item.get("atoms")
        if include_atoms and not isinstance(atoms, dict):
            filtered["missing_atoms"] += 1
            continue
        if not _is_finite_number(item.get(target)):
            filtered["invalid_target"] += 1
            continue

        description = item.get("description")
        if require_description and (
            not isinstance(description, str) or not description.strip()
        ):
            filtered["missing_description"] += 1
            continue

        record = {
            "mp_id": material_id,
            "formula": str(item.get("formula", "")),
            target: float(item[target]),
            "description": description if isinstance(description, str) else "",
            "_material_id": material_id,
            "_target": float(item[target]),
            "_description": description if isinstance(description, str) else "",
        }
        if include_atoms:
            record["atoms"] = atoms
        records[material_id] = record

    if not records:
        raise ValueError("No valid MP records remain after filtering")
    return records, filtered, raw_count


def text_fingerprint(records, text_field="description"):
    """Order-independent SHA256 over exact (material ID, text) pairs."""
    digest = hashlib.sha256()
    for material_id in sorted(records):
        record = records[material_id]
        if text_field == "description":
            text = record.get("_description", "")
        else:
            text = record.get(text_field, "")
        if not isinstance(text, str):
            text = ""
        digest.update(material_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
