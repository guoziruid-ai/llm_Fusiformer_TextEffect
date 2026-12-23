#!/usr/bin/env python3
"""Controlled text-modality ablations on the MEGNet + RoboCrys relaxed dataset.

Modes:
  graph_only    : frozen pretrained graph checkpoint; evaluation only.
  graph_text    : ID-aligned ModernBERT pooled vectors; train text adapters.
  shuffled_text : within-split deranged text vectors; train text adapters.
  zero_text     : zero text signal; train text-conditioned LayerNorms only.

The graph backbone and regression head are always frozen. Offline text features
are loaded from the ID-aligned [N, hidden_size] NumPy cache.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import logging
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PACKAGE_ROOT = Path(__file__).resolve().parent
_CANDIDATES = list(dict.fromkeys(
    [PACKAGE_ROOT, Path.cwd(), *PACKAGE_ROOT.parents, *Path.cwd().parents]
))
PROJECT_ROOT = next(
    (
        candidate
        for candidate in _CANDIDATES
        if (candidate / "data.py").is_file()
        and (
            (candidate / "models" / "text_guided_crysformer.py").is_file()
            or (candidate / "text_guided_crysformer.py").is_file()
        )
    ),
    PACKAGE_ROOT,
)
for import_root in (PROJECT_ROOT, PACKAGE_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

MODES = ("graph_only", "graph_text", "shuffled_text", "zero_text")
SPLIT_NAMES = ("train", "validation", "test")
EXPECTED_COUNTS = {"train": 55312, "validation": 4642, "test": 3911}


def load_root_data_module():
    """Load root data.py explicitly to avoid collision with the data/ package."""
    path = PROJECT_ROOT / "data.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot find root data.py under {PROJECT_ROOT}. "
            "Run this script from the MEGNet Fusiformer project."
        )
    spec = importlib.util.spec_from_file_location("_megnet_text_effect_data", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import data module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_model_class():
    try:
        from models.text_guided_crysformer import TextGuidedCrysformer
        return TextGuidedCrysformer
    except ImportError:
        from text_guided_crysformer import TextGuidedCrysformer
        return TextGuidedCrysformer


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(value, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, default=str)


def parse_args():
    p = argparse.ArgumentParser(
        "Fusiformer text-effect experiment on MEGNet + RoboCrys relaxed descriptions"
    )
    p.add_argument(
        "--data_path",
        default="./data/megnet_robocrys_relaxed_v1/megnet_with_robocrys_relaxed.json",
    )
    p.add_argument(
        "--split_file",
        default="./data/megnet_robocrys_relaxed_v1/actual_split_ids_matched.json",
    )
    p.add_argument("--graph_checkpoint", default="./checkpoints/checkpoint-299.pth")
    p.add_argument(
        "--text_cache_path",
        default="./data/text_cache/megnet_relaxed_modernbert_meanpool_fp16.npy",
        help="Offline ModernBERT masked-mean cache with shape [N,768].",
    )
    p.add_argument(
        "--text_ids_path",
        default="",
        help="Cache row-order IDs JSON; defaults to <cache_stem>_ids.json.",
    )
    p.add_argument(
        "--text_split_indices_path",
        default="",
        help="Saved split row indices JSON; defaults to <cache_stem>_split_indices.json.",
    )
    p.add_argument(
        "--text_manifest_path",
        default="",
        help="Cache manifest JSON; defaults to <cache_stem>_manifest.json.",
    )
    p.add_argument("--text_hidden_size", type=int, default=768)
    p.add_argument("--target", default="e_form")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--output_dir", default="./runs_megnet/megnet_relaxed_text_effect")
    p.add_argument("--run_name", default="")

    # Keep these settings identical across the four ablations.
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--progress_mininterval", type=float, default=1.0)

    # Dimensions must match the supplied pure-graph checkpoint.
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--edge_input_dim", type=int, default=80)
    p.add_argument("--triplet_input_dim", type=int, default=40)
    p.add_argument("--mlp_ratio", type=float, default=2.0)
    p.add_argument("--min_checkpoint_coverage", type=float, default=0.98)

    p.add_argument("--allow_noncanonical_split", action="store_true")
    p.add_argument("--allow_data_hash_mismatch", action="store_true")
    p.add_argument("--skip_data_hash_check", action="store_true")
    p.add_argument("--skip_cache_finite_check", action="store_true")
    p.add_argument("--max_train_batches", type=int, default=0,
                   help="Debug only: limit training batches per epoch; 0 means full split.")
    p.add_argument("--max_eval_batches", type=int, default=0,
                   help="Debug only: limit validation/test batches; 0 means full split.")
    p.add_argument("--no_pin_memory", action="store_true")
    return p.parse_args()


class TeeStream:
    """Mirror terminal output to a UTF-8 log file."""
    def __init__(self, terminal, file_stream):
        self.terminal = terminal
        self.file_stream = file_stream

    def write(self, value):
        self.terminal.write(value)
        self.file_stream.write(value)
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.file_stream.flush()

    def isatty(self):
        return bool(getattr(self.terminal, "isatty", lambda: False)())

    def fileno(self):
        return self.terminal.fileno()


_LOG_FILE_STREAM = None


def setup_logger(run_dir: Path):
    global _LOG_FILE_STREAM
    _LOG_FILE_STREAM = (Path(run_dir) / "train.log").open(
        "a", encoding="utf-8", buffering=1
    )
    sys.stdout = TeeStream(sys.__stdout__, _LOG_FILE_STREAM)
    sys.stderr = TeeStream(sys.__stderr__, _LOG_FILE_STREAM)

    logger = logging.getLogger(f"megnet_text_effect_{Path(run_dir).name}_{os.getpid()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    return logger


def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True


def _unwrap_split_payload(payload):
    if isinstance(payload, dict) and isinstance(payload.get("splits"), dict):
        return payload["splits"]
    return payload


def _get_split_list(payload: dict, canonical: str) -> List[str]:
    aliases = {
        "train": ("train", "train_ids", "id_train"),
        "validation": (
            "validation", "val", "valid", "validation_ids", "val_ids",
            "valid_ids", "id_validation", "id_val",
        ),
        "test": ("test", "test_ids", "id_test"),
    }
    key = next((k for k in aliases[canonical] if k in payload), None)
    if key is None:
        raise KeyError(
            f"Split file has no {canonical!r} entry; tried {aliases[canonical]}"
        )
    values = payload[key]
    if isinstance(values, dict):
        values = values.get("ids", values.get("material_ids"))
    if not isinstance(values, list) or not values:
        raise ValueError(f"Split {canonical} must be a non-empty list")
    result = [str(x) for x in values]
    if len(result) != len(set(result)):
        raise ValueError(f"Duplicate material IDs within {canonical} split")
    return result


def load_split_ids(split_file: Path, allow_noncanonical: bool = False):
    payload = _unwrap_split_payload(load_json(split_file))
    if not isinstance(payload, dict):
        raise TypeError("Split file must contain a JSON object")
    splits = {name: _get_split_list(payload, name) for name in SPLIT_NAMES}

    sets = {name: set(values) for name, values in splits.items()}
    for left, right in (
        ("train", "validation"), ("train", "test"), ("validation", "test")
    ):
        overlap = sets[left] & sets[right]
        if overlap:
            example = next(iter(overlap))
            raise ValueError(
                f"Split overlap {left}/{right}: {len(overlap)} IDs; example={example}"
            )

    counts = {name: len(splits[name]) for name in SPLIT_NAMES}
    if not allow_noncanonical and counts != EXPECTED_COUNTS:
        raise ValueError(
            f"Expected MEGNet relaxed split counts {EXPECTED_COUNTS}, got {counts}. "
            "Use --allow_noncanonical_split only for a documented custom split."
        )
    return splits


def _resolve_cache_sidecar(cache_path: Path, explicit: str, suffix: str) -> Path:
    if explicit.strip():
        return Path(explicit).expanduser().resolve()
    return cache_path.with_name(cache_path.stem + suffix)


def _load_cache_ids(path: Path) -> List[str]:
    payload = load_json(path)
    if isinstance(payload, dict):
        for key in ("ids", "material_ids", "ordered_ids"):
            if key in payload:
                payload = payload[key]
                break
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"Cache IDs file must contain a non-empty list: {path}")
    ids = [str(x) for x in payload]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs found in text-cache row-order file")
    return ids


def _load_saved_split_indices(path: Path):
    payload = _unwrap_split_payload(load_json(path))
    if isinstance(payload, dict) and isinstance(payload.get("split_indices"), dict):
        payload = payload["split_indices"]
    if not isinstance(payload, dict):
        raise TypeError("Text-cache split-indices file must contain an object")
    result = {}
    for name in SPLIT_NAMES:
        aliases = {
            "train": ("train", "train_indices"),
            "validation": ("validation", "val", "validation_indices", "val_indices"),
            "test": ("test", "test_indices"),
        }[name]
        key = next((k for k in aliases if k in payload), None)
        if key is None:
            raise KeyError(f"Cache split-index file has no {name!r} entry")
        result[name] = [int(x) for x in payload[key]]
    return result


def validate_text_cache(
    args,
    splits: Dict[str, List[str]],
    logger,
):
    cache_path = Path(args.text_cache_path).expanduser().resolve()
    ids_path = _resolve_cache_sidecar(cache_path, args.text_ids_path, "_ids.json")
    indices_path = _resolve_cache_sidecar(
        cache_path, args.text_split_indices_path, "_split_indices.json"
    )
    manifest_path = _resolve_cache_sidecar(
        cache_path, args.text_manifest_path, "_manifest.json"
    )
    for path in (cache_path, ids_path, indices_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required text-cache asset not found: {path}")

    features = np.load(cache_path, mmap_mode="r")
    if features.ndim != 2:
        raise ValueError(f"Text cache must be rank-2 [N,H], got {features.shape}")
    if not np.issubdtype(features.dtype, np.floating):
        raise TypeError(f"Text cache must be floating point, got {features.dtype}")
    if int(features.shape[1]) != int(args.text_hidden_size):
        raise ValueError(
            f"Text cache hidden size {features.shape[1]} != "
            f"--text_hidden_size {args.text_hidden_size}"
        )

    cache_ids = _load_cache_ids(ids_path)
    if features.shape[0] != len(cache_ids):
        raise ValueError(
            f"Cache rows {features.shape[0]} != cache ID count {len(cache_ids)}"
        )

    split_union = set().union(*(set(v) for v in splits.values()))
    cache_id_set = set(cache_ids)
    if split_union != cache_id_set:
        raise ValueError(
            "Split IDs and text-cache IDs do not cover the same materials: "
            f"missing_from_cache={len(split_union - cache_id_set)}, "
            f"extra_in_cache={len(cache_id_set - split_union)}"
        )

    id_to_row = {material_id: row for row, material_id in enumerate(cache_ids)}
    saved_indices = _load_saved_split_indices(indices_path)
    derived_indices = {
        name: [id_to_row[material_id] for material_id in splits[name]]
        for name in SPLIT_NAMES
    }
    for name in SPLIT_NAMES:
        if saved_indices[name] != derived_indices[name]:
            raise ValueError(
                f"Text-cache row-index mismatch in {name}: saved split indices "
                "do not match the split-ID -> cache-row lookup."
            )

    finite_scan = not args.skip_cache_finite_check
    if finite_scan:
        bad_count = 0
        chunk_size = 4096
        for start in range(0, features.shape[0], chunk_size):
            block = np.asarray(features[start:start + chunk_size])
            bad_count += int((~np.isfinite(block)).sum())
            if bad_count:
                break
        if bad_count:
            raise ValueError(
                f"Text cache contains non-finite values (at least {bad_count})"
            )

    manifest = load_json(manifest_path)
    data_hash = None
    if not args.skip_data_hash_check:
        data_hash = sha256_file(Path(args.data_path).expanduser().resolve())
        expected_data_hash = manifest.get("dataset_sha256")
        if expected_data_hash and data_hash != expected_data_hash:
            message = (
                f"Dataset SHA256 mismatch: cache manifest={expected_data_hash}, "
                f"actual={data_hash}"
            )
            if not args.allow_data_hash_mismatch:
                raise RuntimeError(
                    message + " (use --allow_data_hash_mismatch only for a documented variant)"
                )
            logger.warning(message)

    split_hash = sha256_file(Path(args.split_file).expanduser().resolve())
    expected_split_hash = manifest.get("split_sha256")
    if expected_split_hash and split_hash != expected_split_hash:
        raise RuntimeError(
            f"Split SHA256 mismatch: cache manifest={expected_split_hash}, actual={split_hash}"
        )

    report = {
        "status": "passed",
        "cache_path": str(cache_path),
        "ids_path": str(ids_path),
        "split_indices_path": str(indices_path),
        "manifest_path": str(manifest_path),
        "shape": list(features.shape),
        "dtype": str(features.dtype),
        "pooling": manifest.get("pooling", manifest.get("pooling_method", "not_recorded")),
        "cache_rows": len(cache_ids),
        "split_counts": {name: len(splits[name]) for name in SPLIT_NAMES},
        "ids_unique": True,
        "split_union_equals_cache_ids": True,
        "saved_split_indices_match_id_lookup": True,
        "finite_scan": finite_scan,
        "dataset_sha256": data_hash,
        "split_sha256": split_hash,
        "manifest": manifest,
    }
    logger.info(
        "Text cache validated: shape=%s dtype=%s | train/val/test=%s/%s/%s",
        tuple(features.shape), features.dtype,
        len(splits["train"]), len(splits["validation"]), len(splits["test"]),
    )
    return features, cache_ids, id_to_row, report


def make_derangement(material_ids: List[str], seed: int) -> Dict[str, str]:
    """Deterministic within-split derangement; no sample receives its own text."""
    if len(material_ids) < 2:
        raise ValueError("Need at least two samples for shuffled_text")
    rng = np.random.default_rng(seed)
    permuted = [material_ids[i] for i in rng.permutation(len(material_ids))]
    return {
        permuted[i]: permuted[(i + 1) % len(permuted)]
        for i in range(len(permuted))
    }


def move_to_device(value, device):
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    if hasattr(value, "to"):
        return value.to(device, non_blocking=True)
    return value


def set_epoch_lr(optimizer, base_lr, epoch, total_epochs, warmup_epochs):
    if warmup_epochs > 0 and epoch < warmup_epochs:
        factor = float(epoch + 1) / float(warmup_epochs)
    else:
        span = max(1, total_epochs - warmup_epochs - 1)
        progress = min(1.0, max(0.0, (epoch - warmup_epochs) / span))
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    lr = base_lr * factor
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def aggregate_metrics(predictions, targets):
    diff = predictions - targets
    mse = (diff ** 2).mean()
    return {
        "mae": float(diff.abs().mean().item()),
        "mse": float(mse.item()),
        "rmse": float(torch.sqrt(mse).item()),
        "n": int(targets.shape[0]),
    }


def run_epoch(
    model,
    loader,
    device,
    *,
    optimizer=None,
    scaler=None,
    amp=False,
    grad_clip=1.0,
    epoch=0,
    total_epochs=1,
    warmup_epochs=0,
    base_lr=1e-4,
    phase="eval",
    progress_mininterval=1.0,
    max_batches=0,
):
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None

    training = optimizer is not None
    model.train(training)
    all_pred, all_target, all_ids = [], [], []
    total_loss = 0.0
    total_abs = 0.0
    total_n = 0
    started = time.perf_counter()
    current_lr = (
        set_epoch_lr(optimizer, base_lr, epoch, total_epochs, warmup_epochs)
        if training else None
    )

    iterator = loader
    if tqdm is not None:
        iterator = tqdm(
            loader,
            desc=phase,
            dynamic_ncols=True,
            leave=False,
            mininterval=max(0.1, float(progress_mininterval)),
            file=sys.stdout,
        )

    for batch_index, (inputs, targets, material_ids) in enumerate(iterator, start=1):
        inputs = move_to_device(inputs, device)
        targets = targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        amp_enabled = bool(amp and device.type == "cuda")
        with torch.set_grad_enabled(training):
            if amp_enabled:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    predictions = model(inputs)
                    loss = F.mse_loss(predictions, targets)
            else:
                predictions = model(inputs)
                loss = F.mse_loss(predictions, targets)

        if training:
            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        grad_clip,
                    )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        grad_clip,
                    )
                optimizer.step()

        batch_n = int(targets.shape[0])
        total_loss += float(loss.detach().item()) * batch_n
        total_abs += float((predictions.detach() - targets).abs().sum().item())
        total_n += batch_n
        all_pred.append(predictions.detach().float().cpu())
        all_target.append(targets.detach().float().cpu())
        all_ids.extend([str(x) for x in material_ids])

        if tqdm is not None:
            iterator.set_postfix({
                "mse": f"{total_loss / max(total_n, 1):.5f}",
                "mae": f"{total_abs / max(total_n, 1):.5f}",
                **({"lr": f"{current_lr:.2e}"} if current_lr is not None else {}),
            })
        if max_batches > 0 and batch_index >= max_batches:
            break

    if not all_pred:
        raise RuntimeError(f"No batches processed during phase={phase}")
    predictions = torch.cat(all_pred, dim=0)
    targets = torch.cat(all_target, dim=0)
    metrics = aggregate_metrics(predictions, targets)
    metrics["loss"] = total_loss / max(total_n, 1)
    metrics["seconds"] = float(time.perf_counter() - started)
    metrics["samples_per_second"] = total_n / max(metrics["seconds"], 1e-9)
    if current_lr is not None:
        metrics["lr"] = current_lr
    return metrics, predictions, targets, all_ids


def append_history(path: Path, row: dict, write_header=False):
    fields = [
        "epoch", "lr", "train_loss", "train_mae", "train_rmse",
        "val_loss", "val_mae", "val_rmse", "best_val_mae",
        "epoch_seconds", "train_samples_per_second", "gpu_peak_memory_gb",
    ]
    with Path(path).open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fields})
        f.flush()


def atomic_torch_save(payload, path: Path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict", "model_state_dict", "net"):
            value = checkpoint.get(key)
            if isinstance(value, dict) and value and all(
                torch.is_tensor(v) for v in value.values()
            ):
                return value
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint
    raise ValueError("Cannot locate a tensor state_dict in graph checkpoint")


def load_graph_checkpoint(model, checkpoint_path: Path, min_numel_coverage=0.98):
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    source = extract_state_dict(checkpoint)
    normalized_source = {}
    for key, value in source.items():
        while key.startswith("module."):
            key = key[len("module."):]
        normalized_source[key] = value

    target = model.state_dict()
    matched = {}
    shape_mismatch = []
    unexpected = []
    skipped_text_adapter = []
    for key, value in normalized_source.items():
        if model._is_text_adapter_parameter(key) or key.startswith("text_encoder."):
            skipped_text_adapter.append(key)
            continue
        if key not in target:
            unexpected.append(key)
        elif tuple(value.shape) != tuple(target[key].shape):
            shape_mismatch.append({
                "key": key,
                "checkpoint_shape": list(value.shape),
                "model_shape": list(target[key].shape),
            })
        else:
            matched[key] = value

    expected_graph_keys = [
        key for key in target
        if not model._is_text_adapter_parameter(key)
        and not key.startswith("text_encoder.")
    ]
    matched_graph_keys = [key for key in matched if key in expected_graph_keys]
    total_numel = sum(target[key].numel() for key in expected_graph_keys)
    loaded_numel = sum(target[key].numel() for key in matched_graph_keys)
    coverage = loaded_numel / max(total_numel, 1)
    missing = sorted(set(expected_graph_keys) - set(matched_graph_keys))

    args_meta = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    if hasattr(args_meta, "__dict__"):
        args_meta = vars(args_meta)
    elif not isinstance(args_meta, dict):
        args_meta = {"repr": repr(args_meta)}

    report = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "source_tensor_count": len(normalized_source),
        "matched_tensor_count": len(matched),
        "expected_graph_tensor_count": len(expected_graph_keys),
        "matched_graph_tensor_count": len(matched_graph_keys),
        "graph_numel_coverage": coverage,
        "missing_graph_keys": missing,
        "shape_mismatch": shape_mismatch,
        "unexpected_source_keys": unexpected[:100],
        "skipped_text_adapter_keys": skipped_text_adapter[:100],
        "checkpoint_args": args_meta,
    }
    if coverage < min_numel_coverage:
        raise RuntimeError(
            f"Graph checkpoint coverage {coverage:.4%} is below required "
            f"{min_numel_coverage:.2%}; inspect checkpoint_load_report.json"
        )
    model.load_state_dict(matched, strict=False)
    return report


def validate_freeze_policy(model, mode: str):
    freeze_report = model.freeze_graph_backbone(mode=mode)
    trainable_names = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    invalid = [
        name for name in trainable_names
        if not model._is_text_adapter_parameter(name)
    ]
    if invalid:
        raise RuntimeError(
            "Freeze-policy violation: non-text parameters remain trainable: "
            + ", ".join(invalid[:20])
        )
    if mode == "graph_only" and trainable_names:
        raise RuntimeError("graph_only must be fully frozen and evaluation-only")
    if mode in {"graph_text", "shuffled_text"} and not trainable_names:
        raise RuntimeError(f"{mode} unexpectedly has no trainable text adapters")
    if mode == "zero_text":
        invalid_zero = [
            name for name in trainable_names
            if ".norm_text_node." not in name and ".norm_text_edge." not in name
        ]
        if invalid_zero:
            raise RuntimeError(
                "zero_text must train only text-conditioned LayerNorms: "
                + ", ".join(invalid_zero[:20])
            )
    return freeze_report


def build_dataset_class(DATA):
    class TextEffectCrystalDataset(DATA.CrystalDataset):
        def __init__(
            self,
            material_ids,
            records,
            *,
            text_features,
            id_to_row,
            mode,
            split_name,
            seed,
        ):
            super().__init__(material_ids, records)
            self.text_features = text_features
            self.id_to_row = id_to_row
            self.mode = mode
            self.split_name = split_name
            self.text_source_id = {}
            if mode == "shuffled_text":
                self.text_source_id = make_derangement(
                    [str(x) for x in material_ids], seed
                )

        def __getitem__(self, index):
            inputs, target = super().__getitem__(index)
            material_id = str(self.material_ids[index])
            inputs = dict(inputs)
            if self.mode in {"graph_text", "shuffled_text"}:
                source_id = self.text_source_id.get(material_id, material_id)
                row = self.id_to_row[source_id]
                vector = np.array(
                    self.text_features[row], dtype=np.float32, copy=True
                )
                inputs["text_embedding"] = torch.from_numpy(vector)
            return inputs, target, material_id

        def collate(self, samples):
            import dgl
            inputs, labels, material_ids = zip(*samples)
            graphs, line_graphs = zip(
                *(item["graph_input"] for item in inputs)
            )
            batch = {
                "graph_input": [dgl.batch(graphs), dgl.batch(line_graphs)],
                "text_mode": self.mode,
            }
            if self.mode in {"graph_text", "shuffled_text"}:
                batch["text_embedding"] = torch.stack(
                    [item["text_embedding"] for item in inputs]
                )
            return batch, torch.stack(labels), list(material_ids)

        def collect(self):
            return self.collate

    return TextEffectCrystalDataset


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("epochs/batch_size must be positive and num_workers >= 0")
    if args.max_train_batches < 0 or args.max_eval_batches < 0:
        raise ValueError("max batch limits must be >= 0")
    if args.text_hidden_size < 1:
        raise ValueError("--text_hidden_size must be positive")
    if (args.depth, args.embed_dim, args.num_heads) != (6, 128, 8):
        print(
            "WARNING: model dimensions differ from supplied graph checkpoint "
            "defaults (depth=6, embed_dim=128, num_heads=8).",
            flush=True,
        )

    # Import DGL-backed modules only after argparse has handled --help.
    DATA = load_root_data_module()
    TextGuidedCrysformer = load_model_class()

    split_path = Path(args.split_file).expanduser().resolve()
    data_path = Path(args.data_path).expanduser().resolve()
    graph_checkpoint_path = Path(args.graph_checkpoint).expanduser().resolve()
    splits = load_split_ids(
        split_path, allow_noncanonical=args.allow_noncanonical_split
    )

    set_seed(args.seed, args.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cached_text = args.mode in {"graph_text", "shuffled_text"}

    run_name = args.run_name or (
        f"{args.mode}_seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    run_dir = Path(args.output_dir).expanduser().resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    logger = setup_logger(run_dir)
    started = time.perf_counter()
    training_started = time.perf_counter()

    logger.info("=" * 78)
    logger.info("FUSIFORMER MEGNET + ROBOCRYS TEXT EFFECT EXPERIMENT")
    logger.info("Mode=%s | target=%s | seed=%d | device=%s", args.mode, args.target, args.seed, device)
    logger.info(
        "Split counts: train=%d validation=%d test=%d",
        len(splits["train"]), len(splits["validation"]), len(splits["test"]),
    )
    logger.info("Dataset: %s", data_path)
    logger.info("Split: %s", split_path)
    logger.info("Graph checkpoint: %s", graph_checkpoint_path)
    logger.info(
        "Text input: %s",
        str(Path(args.text_cache_path).expanduser().resolve())
        if use_cached_text else "not used by this mode",
    )

    config_payload = vars(args).copy()
    config_payload.update({
        "resolved_run_dir": str(run_dir),
        "resolved_data_path": str(data_path),
        "resolved_split_path": str(split_path),
        "resolved_graph_checkpoint": str(graph_checkpoint_path),
    })
    save_json(config_payload, run_dir / "config.json")

    text_features = None
    text_ids = None
    id_to_row = None
    cache_report = {"used": False, "mode": args.mode}
    if use_cached_text:
        text_features, text_ids, id_to_row, cache_report = validate_text_cache(
            args, splits, logger
        )
        cache_report["used"] = True
    save_json(cache_report, run_dir / "text_cache_report.json")

    data_hash = None
    if not args.skip_data_hash_check and not use_cached_text:
        data_hash = sha256_file(data_path)
    split_hash = sha256_file(split_path)

    logger.info("Loading MEGNet records...")
    data_started = time.perf_counter()
    records = DATA.read_megnet(str(data_path), targets=(args.target,))
    if not isinstance(records, dict):
        raise TypeError(
            f"DATA.read_megnet must return an ID-keyed dict, got {type(records).__name__}"
        )
    records = {str(key): value for key, value in records.items()}
    record_ids = set(records.keys())
    split_union = set().union(*(set(v) for v in splits.values()))
    if record_ids != split_union:
        raise ValueError(
            "MEGNet record IDs differ from split IDs: "
            f"missing_records={len(split_union - record_ids)}, "
            f"extra_records={len(record_ids - split_union)}"
        )
    logger.info(
        "Loaded %d MEGNet records | target=%s | load_time=%.1fs",
        len(records), args.target, time.perf_counter() - data_started,
    )

    if use_cached_text:
        manifest = cache_report.get("manifest", {})
        if data_hash is None:
            data_hash = manifest.get("dataset_sha256")
    else:
        manifest = {}

    Dataset = build_dataset_class(DATA)
    seed_offsets = {"train": 101, "validation": 211, "test": 307}
    datasets = {}
    for split_name in SPLIT_NAMES:
        datasets[split_name] = Dataset(
            splits[split_name],
            records,
            text_features=text_features,
            id_to_row=id_to_row,
            mode=args.mode,
            split_name=split_name,
            seed=args.seed + seed_offsets[split_name],
        )

    pin_memory = device.type == "cuda" and not args.no_pin_memory
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    train_loader = DataLoader(
        datasets["train"],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=datasets["train"].collect(),
        generator=train_generator,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        datasets["validation"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=datasets["validation"].collect(),
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=datasets["test"].collect(),
        persistent_workers=args.num_workers > 0,
    )
    logger.info(
        "DataLoaders ready: batch=%d workers=%d batches(train/val/test)=%d/%d/%d",
        args.batch_size, args.num_workers,
        len(train_loader), len(val_loader), len(test_loader),
    )

    model = TextGuidedCrysformer(
        targets=[args.target],
        depth=args.depth,
        edge_input_dim=args.edge_input_dim,
        triplet_input_dim=args.triplet_input_dim,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        text_hidden_size=args.text_hidden_size,
        text_encoder_path=None,
        load_text_encoder=False,
        freeze_text_encoder=True,
    )
    checkpoint_report = load_graph_checkpoint(
        model,
        graph_checkpoint_path,
        min_numel_coverage=args.min_checkpoint_coverage,
    )
    save_json(checkpoint_report, run_dir / "checkpoint_load_report.json")
    checkpoint_targets = checkpoint_report.get("checkpoint_args", {}).get("targets")
    if checkpoint_targets and args.target not in checkpoint_targets:
        raise ValueError(
            f"Graph checkpoint targets={checkpoint_targets}, requested target={args.target}"
        )
    logger.info(
        "Graph checkpoint loaded: coverage=%.4f%% | SHA256=%s",
        checkpoint_report["graph_numel_coverage"] * 100.0,
        checkpoint_report["checkpoint_sha256"],
    )

    freeze_report = validate_freeze_policy(model, args.mode)
    save_json(freeze_report, run_dir / "freeze_report.json")
    model.to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)
    logger.info(
        "Freeze policy=%s | graph frozen=%s | text adapters trainable=%s | "
        "text adapters frozen=%s | regression head frozen=%s",
        freeze_report["policy"],
        f"{freeze_report['graph_frozen_parameters']:,}",
        f"{freeze_report['text_adapter_trainable_parameters']:,}",
        f"{freeze_report['text_adapter_frozen_parameters']:,}",
        freeze_report["regression_head_frozen"],
    )
    logger.info("Trainable parameter count: %s", f"{trainable_count:,}")

    optimizer = None
    if args.mode != "graph_only":
        optimizer = torch.optim.AdamW(
            trainable,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999),
        )
    amp_enabled = bool(args.amp and device.type == "cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    logger.info(
        "AMP=%s | pin_memory=%s | cached_text=%s",
        amp_enabled, pin_memory, use_cached_text,
    )
    logger.info(
        "Start: train=%d validation=%d test=%d",
        len(datasets["train"]), len(datasets["validation"]), len(datasets["test"]),
    )

    best_val = float("inf")
    best_epoch = -1
    stale_epochs = 0
    history_path = run_dir / "epoch_metrics.csv"

    if args.mode == "graph_only":
        logger.info("graph_only: frozen graph baseline; evaluation only.")
        val_metrics, _, _, _ = run_epoch(
            model,
            val_loader,
            device,
            phase="frozen graph validation",
            progress_mininterval=args.progress_mininterval,
            max_batches=args.max_eval_batches,
        )
        best_val = val_metrics["mae"]
        best_epoch = 0
        atomic_torch_save({
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "epoch": 0,
            "best_val_mae": best_val,
            "args": vars(args),
            "graph_checkpoint_sha256": checkpoint_report["checkpoint_sha256"],
            "dataset_sha256": data_hash,
            "split_sha256": split_hash,
            "text_cache": cache_report,
            "freeze_report": freeze_report,
        }, run_dir / "best.pt")
        append_history(
            history_path,
            {
                "epoch": 0,
                "val_loss": val_metrics["loss"],
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
                "best_val_mae": best_val,
                "epoch_seconds": val_metrics["seconds"],
                "gpu_peak_memory_gb": (
                    torch.cuda.max_memory_allocated(device) / 1024**3
                    if device.type == "cuda" else 0.0
                ),
            },
            write_header=True,
        )
        logger.info(
            "Frozen graph validation | MSE=%.6f MAE=%.6f RMSE=%.6f",
            val_metrics["mse"], val_metrics["mae"], val_metrics["rmse"],
        )
    else:
        for epoch in range(args.epochs):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            epoch_started = time.perf_counter()
            logger.info("----- Epoch %03d/%03d -----", epoch + 1, args.epochs)

            train_metrics, _, _, _ = run_epoch(
                model,
                train_loader,
                device,
                optimizer=optimizer,
                scaler=scaler,
                amp=amp_enabled,
                grad_clip=args.grad_clip,
                epoch=epoch,
                total_epochs=args.epochs,
                warmup_epochs=args.warmup_epochs,
                base_lr=args.lr,
                phase=f"train {epoch + 1}/{args.epochs}",
                progress_mininterval=args.progress_mininterval,
                max_batches=args.max_train_batches,
            )
            val_metrics, _, _, _ = run_epoch(
                model,
                val_loader,
                device,
                phase=f"valid {epoch + 1}/{args.epochs}",
                progress_mininterval=args.progress_mininterval,
                max_batches=args.max_eval_batches,
            )

            improved = val_metrics["mae"] < best_val - args.min_delta
            if improved:
                best_val = val_metrics["mae"]
                best_epoch = epoch + 1
                stale_epochs = 0
                atomic_torch_save({
                    "model": {
                        k: v.detach().cpu()
                        for k, v in model.state_dict().items()
                    },
                    "epoch": best_epoch,
                    "best_val_mae": best_val,
                    "args": vars(args),
                    "graph_checkpoint_sha256": checkpoint_report["checkpoint_sha256"],
                    "dataset_sha256": data_hash,
                    "split_sha256": split_hash,
                    "text_cache": cache_report,
                    "freeze_report": freeze_report,
                }, run_dir / "best.pt")
                logger.info(
                    "NEW BEST | epoch=%d | validation MAE=%.8f",
                    best_epoch, best_val,
                )
            else:
                stale_epochs += 1

            epoch_seconds = time.perf_counter() - epoch_started
            peak_memory_gb = (
                torch.cuda.max_memory_allocated(device) / 1024**3
                if device.type == "cuda" else 0.0
            )
            row = {
                "epoch": epoch + 1,
                "lr": train_metrics.get("lr", ""),
                "train_loss": train_metrics["loss"],
                "train_mae": train_metrics["mae"],
                "train_rmse": train_metrics["rmse"],
                "val_loss": val_metrics["loss"],
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
                "best_val_mae": best_val,
                "epoch_seconds": epoch_seconds,
                "train_samples_per_second": train_metrics["samples_per_second"],
                "gpu_peak_memory_gb": peak_memory_gb,
            }
            append_history(history_path, row, write_header=(epoch == 0))
            logger.info(
                "Epoch %03d/%03d | lr=%.3e | train MSE=%.6f MAE=%.6f RMSE=%.6f | "
                "val MSE=%.6f MAE=%.6f RMSE=%.6f | best=%.6f @ %d | "
                "time=%.1fs | %.1f samples/s | GPU peak=%.2f GiB",
                epoch + 1, args.epochs, train_metrics.get("lr", args.lr),
                train_metrics["mse"], train_metrics["mae"], train_metrics["rmse"],
                val_metrics["mse"], val_metrics["mae"], val_metrics["rmse"],
                best_val, best_epoch, epoch_seconds,
                train_metrics["samples_per_second"], peak_memory_gb,
            )
            if args.patience > 0 and stale_epochs >= args.patience:
                logger.info(
                    "EARLY STOP | no validation MAE improvement for %d epochs",
                    args.patience,
                )
                break

    if best_epoch < 0:
        raise RuntimeError("No valid best checkpoint was produced")

    logger.info("Loading best checkpoint for final test evaluation.")
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(best["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Best checkpoint mismatch: missing={incompatible.missing_keys[:10]}, "
            f"unexpected={incompatible.unexpected_keys[:10]}"
        )
    model.to(device)
    test_metrics, predictions, targets, test_ids = run_epoch(
        model,
        test_loader,
        device,
        phase="final test",
        progress_mininterval=args.progress_mininterval,
        max_batches=args.max_eval_batches,
    )

    test_metrics.update({
        "dataset_family": "MEGNet-RoboCrys-Relaxed",
        "mode": args.mode,
        "best_epoch": best_epoch,
        "best_val_mae": best_val,
        "target": args.target,
        "n_test_evaluated": int(test_metrics["n"]),
        "test_split_size": len(datasets["test"]),
        "graph_checkpoint_sha256": checkpoint_report["checkpoint_sha256"],
        "dataset_sha256": data_hash,
        "split_sha256": split_hash,
        "freeze_policy": freeze_report["policy"],
        "graph_frozen_parameters": freeze_report["graph_frozen_parameters"],
        "text_adapter_trainable_parameters": freeze_report["text_adapter_trainable_parameters"],
        "text_adapter_frozen_parameters": freeze_report["text_adapter_frozen_parameters"],
        "regression_head_frozen": freeze_report["regression_head_frozen"],
        "debug_max_train_batches": args.max_train_batches,
        "debug_max_eval_batches": args.max_eval_batches,
    })
    save_json(test_metrics, run_dir / "test_metrics.json")

    prediction_path = run_dir / "test_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["material_id", "formula", "target", "prediction", "absolute_error"],
        )
        writer.writeheader()
        for i, material_id in enumerate(test_ids):
            record = records.get(material_id, {})
            target_value = float(targets[i].reshape(-1)[0].item())
            pred_value = float(predictions[i].reshape(-1)[0].item())
            writer.writerow({
                "material_id": material_id,
                "formula": record.get("formula", "") if isinstance(record, dict) else "",
                "target": target_value,
                "prediction": pred_value,
                "absolute_error": abs(pred_value - target_value),
            })

    summary = {
        "dataset_family": "MEGNet-RoboCrys-Relaxed",
        "mode": args.mode,
        "best_epoch": best_epoch,
        "best_val_mae": best_val,
        "test_metrics": test_metrics,
        "run_directory": str(run_dir),
        "graph_checkpoint_sha256": checkpoint_report["checkpoint_sha256"],
        "dataset_sha256": data_hash,
        "split_sha256": split_hash,
        "text_cache": cache_report,
        "total_training_seconds": time.perf_counter() - training_started,
        "total_wall_seconds": time.perf_counter() - started,
    }
    save_json(summary, run_dir / "run_summary.json")

    logger.info("=" * 78)
    logger.info(
        "FINISHED %s | test MAE=%.6f RMSE=%.6f MSE=%.8f | best epoch=%d",
        args.mode, test_metrics["mae"], test_metrics["rmse"],
        test_metrics["mse"], best_epoch,
    )
    logger.info("Saved run directory: %s", run_dir)
    logger.info("Saved best model: %s", run_dir / "best.pt")
    logger.info("Saved metrics: %s", run_dir / "test_metrics.json")
    logger.info("Saved predictions: %s", prediction_path)
    logger.info("Saved epoch history: %s", history_path)
    logger.info(
        "Total wall time: %.1f minutes",
        (time.perf_counter() - started) / 60.0,
    )


if __name__ == "__main__":
    main()
