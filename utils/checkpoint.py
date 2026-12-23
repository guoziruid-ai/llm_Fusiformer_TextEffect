"""Robust loading of a pure-graph Crysformer checkpoint into the text model."""
import hashlib
import json
from pathlib import Path

import torch


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict", "model_state_dict", "net"):
            value = checkpoint.get(key)
            if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
                return value
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint
    raise ValueError("Cannot locate a tensor state_dict in the checkpoint")


def _normalise_key(key):
    prefixes = ("module.",)
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key


def _is_text_only_key(key):
    return (
        key.startswith("text_proj.")
        or key.startswith("text_encoder.")
        or ".text_cross_attn_node." in key
        or ".text_cross_attn_edge." in key
        or ".norm_text_node." in key
        or ".norm_text_edge." in key
    )


def load_graph_checkpoint(model, checkpoint_path, *, min_numel_coverage=0.98):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Graph checkpoint not found: {checkpoint_path}")

    # Explicit weights_only=False is needed for trusted training checkpoints
    # containing optimizer/args metadata on newer PyTorch versions.
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    source_state = _extract_state_dict(checkpoint)
    source_state = {_normalise_key(k): v for k, v in source_state.items()}
    target_state = model.state_dict()

    matched = {}
    shape_mismatch = []
    unexpected = []
    for key, value in source_state.items():
        if key not in target_state:
            unexpected.append(key)
        elif tuple(value.shape) != tuple(target_state[key].shape):
            shape_mismatch.append({
                "key": key,
                "checkpoint_shape": list(value.shape),
                "model_shape": list(target_state[key].shape),
            })
        else:
            matched[key] = value

    expected_graph_keys = [k for k in target_state if not _is_text_only_key(k)]
    matched_graph_keys = [k for k in matched if k in expected_graph_keys]
    total_graph_numel = sum(target_state[k].numel() for k in expected_graph_keys)
    loaded_graph_numel = sum(target_state[k].numel() for k in matched_graph_keys)
    coverage = loaded_graph_numel / max(total_graph_numel, 1)
    missing_graph = sorted(set(expected_graph_keys) - set(matched_graph_keys))

    checkpoint_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    if hasattr(checkpoint_args, "__dict__"):
        checkpoint_args = vars(checkpoint_args)
    elif not isinstance(checkpoint_args, dict):
        checkpoint_args = {"repr": repr(checkpoint_args)}

    report = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_top_level_keys": list(checkpoint.keys()) if isinstance(checkpoint, dict) else [],
        "checkpoint_args": checkpoint_args,
        "source_tensor_count": len(source_state),
        "matched_tensor_count": len(matched),
        "expected_graph_tensor_count": len(expected_graph_keys),
        "matched_graph_tensor_count": len(matched_graph_keys),
        "graph_numel_coverage": coverage,
        "missing_graph_keys": missing_graph,
        "shape_mismatch": shape_mismatch,
        "unexpected_source_keys": unexpected[:100],
    }

    if coverage < min_numel_coverage:
        raise RuntimeError(
            "Graph checkpoint compatibility is insufficient: "
            f"matched graph numel coverage={coverage:.4%}, required={min_numel_coverage:.2%}. "
            "Inspect checkpoint_load_report.json / model key names before training."
        )

    model.load_state_dict(matched, strict=False)
    return report


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
