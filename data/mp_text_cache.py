"""MP-specific ID-aligned ModernBERT pooled embedding cache validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .mp_split_utils import text_fingerprint

CACHE_FORMAT = "mp2018-modernbert-meanpool-v1"
POOLING_NAME = "attention_masked_mean_last_hidden_state_including_special_tokens"


def _sidecar_paths(cache_path):
    cache_path = Path(cache_path)
    return Path(str(cache_path) + ".ids.json"), Path(str(cache_path) + ".meta.json")


def load_text_embedding_cache(cache_path, records, *, text_field="description",
                              max_length=512, text_encoder_path=None):
    cache_path = Path(cache_path).expanduser().resolve()
    ids_path, meta_path = _sidecar_paths(cache_path)
    missing = [str(p) for p in (cache_path, ids_path, meta_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "MP text cache is incomplete. Missing files:\n  " + "\n  ".join(missing)
            + "\nRun precompute_text_embeddings_mp.py first."
        )

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    with ids_path.open("r", encoding="utf-8") as f:
        material_ids = json.load(f)

    if meta.get("cache_format") != CACHE_FORMAT:
        raise ValueError(
            f"Unsupported MP cache format {meta.get('cache_format')!r}; "
            f"expected {CACHE_FORMAT!r}. Do not reuse a JARVIS cache."
        )
    if meta.get("dataset_family") != "MP2018.6.1":
        raise ValueError(f"Cache dataset_family={meta.get('dataset_family')!r}, expected MP2018.6.1")
    if meta.get("encoder_family") != "ModernBERT":
        raise ValueError(f"Cache encoder_family={meta.get('encoder_family')!r}; expected ModernBERT")
    if meta.get("text_field") != text_field:
        raise ValueError(f"Cache text_field={meta.get('text_field')!r}, requested {text_field!r}")
    if int(meta.get("max_length", -1)) != int(max_length):
        raise ValueError(
            f"Cache max_length={meta.get('max_length')}, requested {max_length}; regenerate cache."
        )
    if meta.get("pooling") != POOLING_NAME:
        raise ValueError(f"Unexpected pooling method: {meta.get('pooling')!r}")

    current_fingerprint = text_fingerprint(records, text_field=text_field)
    if current_fingerprint != meta.get("text_fingerprint"):
        raise ValueError(
            "MP text cache fingerprint does not match current MP descriptions. "
            "The cache may belong to another dataset or description version."
        )

    if not isinstance(material_ids, list) or len(material_ids) != len(set(material_ids)):
        raise ValueError("MP cache ID sidecar must be a list of unique material IDs")

    array = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    if array.ndim != 2:
        raise ValueError(f"Expected MP pooled cache [N,D], got {array.shape}")
    if array.shape[0] != len(material_ids):
        raise ValueError(f"Cache rows={array.shape[0]} but ID count={len(material_ids)}")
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
            f"MP cache IDs differ from dataset IDs. Missing={missing_ids}; extra={extra_ids}"
        )

    if text_encoder_path:
        config_path = Path(text_encoder_path).expanduser() / "config.json"
        expected_hash = meta.get("encoder_config_sha256")
        if config_path.is_file() and expected_hash:
            digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
            if digest != expected_hash:
                raise ValueError("ModernBERT config hash differs from MP cache metadata")

    id_to_row = {material_id: i for i, material_id in enumerate(material_ids)}
    report = {
        "cache_path": str(cache_path),
        "ids_path": str(ids_path),
        "meta_path": str(meta_path),
        "cache_format": meta["cache_format"],
        "dataset_family": meta["dataset_family"],
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "hidden_size": int(array.shape[1]),
        "pooling": meta["pooling"],
        "text_fingerprint": current_fingerprint,
        "encoder_name_or_path": meta.get("encoder_name_or_path", ""),
        "max_length": int(meta["max_length"]),
    }
    return array, id_to_row, report
