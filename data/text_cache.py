"""ID-aligned pooled text embedding cache utilities for JARVIS."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

CACHE_FORMAT = "jarvis-modernbert-meanpool-v1"
POOLING_NAME = "attention_masked_mean_last_hidden_state_including_special_tokens"


def _sidecar_paths(cache_path):
    cache_path = Path(cache_path)
    return (
        Path(str(cache_path) + ".ids.json"),
        Path(str(cache_path) + ".meta.json"),
    )


def text_fingerprint(records, text_field="description"):
    """Order-independent fingerprint over (material ID, exact text) pairs."""
    digest = hashlib.sha256()
    for material_id in sorted(records):
        record = records[material_id]
        text = record.get("_description", "") if text_field == "description" else record.get(text_field, "")
        if not isinstance(text, str):
            text = ""
        digest.update(material_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def load_text_embedding_cache(cache_path, records, *, text_field="description",
                              max_length=512, text_encoder_path=None):
    """Load a cache and validate text identity before exposing ID -> row mapping."""
    cache_path = Path(cache_path).expanduser().resolve()
    ids_path, meta_path = _sidecar_paths(cache_path)
    missing = [str(p) for p in (cache_path, ids_path, meta_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Text cache is incomplete. Missing files:\n  " + "\n  ".join(missing)
            + "\nRun: python precompute_text_embeddings.py --data_path ./data/jarvis_with_description.json"
        )

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    with ids_path.open("r", encoding="utf-8") as f:
        material_ids = json.load(f)

    if meta.get("cache_format") != CACHE_FORMAT:
        raise ValueError(
            f"Unsupported text cache format {meta.get('cache_format')!r}; "
            f"expected {CACHE_FORMAT!r}"
        )
    if meta.get("encoder_family") != "ModernBERT":
        raise ValueError(
            f"Cache encoder_family={meta.get('encoder_family')!r}; expected 'ModernBERT'. "
            "Do not mix MatSciBERT/Qwen caches with this experiment."
        )
    if meta.get("text_field") != text_field:
        raise ValueError(
            f"Cache text_field={meta.get('text_field')!r}, requested {text_field!r}"
        )
    if int(meta.get("max_length", -1)) != int(max_length):
        raise ValueError(
            f"Cache max_length={meta.get('max_length')}, requested {max_length}. "
            "Regenerate the cache with the same --max_length."
        )
    if meta.get("pooling") != POOLING_NAME:
        raise ValueError(f"Unexpected pooling method in cache metadata: {meta.get('pooling')!r}")

    current_fingerprint = text_fingerprint(records, text_field=text_field)
    if current_fingerprint != meta.get("text_fingerprint"):
        raise ValueError(
            "Text cache fingerprint does not match the current JARVIS records. "
            "The cache may belong to another dataset, another description version, "
            "or another filtering rule. Regenerate it for this dataset."
        )

    if not isinstance(material_ids, list) or len(material_ids) != len(set(material_ids)):
        raise ValueError("Cache ID sidecar must be a list of unique material IDs")

    array = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    if array.ndim != 2:
        raise ValueError(f"Expected pooled cache shape [N,D], got {array.shape}")
    if array.shape[0] != len(material_ids):
        raise ValueError(
            f"Cache rows={array.shape[0]} but ID count={len(material_ids)}"
        )
    if int(meta.get("hidden_size", -1)) != int(array.shape[1]):
        raise ValueError("Cache metadata hidden_size does not match NPY shape")
    if meta.get("shape") != list(array.shape):
        raise ValueError("Cache metadata shape does not match NPY shape")
    if array.dtype not in (np.float16, np.float32):
        raise ValueError(f"Unsupported cache dtype {array.dtype}; use float16 or float32")

    cache_ids = set(material_ids)
    record_ids = set(records)
    if cache_ids != record_ids:
        missing_ids = sorted(record_ids - cache_ids)[:5]
        extra_ids = sorted(cache_ids - record_ids)[:5]
        raise ValueError(
            "Cache material IDs do not match current valid JARVIS records. "
            f"Missing examples={missing_ids}; extra examples={extra_ids}"
        )

    if text_encoder_path:
        config_path = Path(text_encoder_path).expanduser() / "config.json"
        expected_hash = meta.get("encoder_config_sha256")
        if config_path.is_file() and expected_hash:
            import hashlib
            digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
            if digest != expected_hash:
                raise ValueError(
                    "Text encoder config hash differs from the cache metadata. "
                    "Use the same ModernBERT model used to create this cache."
                )

    id_to_row = {material_id: i for i, material_id in enumerate(material_ids)}
    report = {
        "cache_path": str(cache_path),
        "ids_path": str(ids_path),
        "meta_path": str(meta_path),
        "cache_format": meta["cache_format"],
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "hidden_size": int(array.shape[1]),
        "pooling": meta["pooling"],
        "text_fingerprint": current_fingerprint,
        "encoder_name_or_path": meta.get("encoder_name_or_path", ""),
        "max_length": int(meta["max_length"]),
    }
    return array, id_to_row, report
