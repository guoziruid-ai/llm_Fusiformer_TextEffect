#!/usr/bin/env python3
"""Train/evaluate frozen-graph CFID ablations on the MEGNet snapshot.

This entrypoint is intentionally independent of the text training script.  It
uses the repository's root ``data.py`` graph builder, but parses the split file
itself because the supplied split uses the key ``validation`` whereas the
legacy ``data.py::split_megnet`` expects ``val``/``id_val``.

Formal modes:
  graph_only    : frozen checkpoint; evaluation only.
  graph_cfid    : aligned 1119-D CFID features; train CFID adapters.
  shuffled_cfid : within-split deranged CFID assignment; train adapters.
  zero_cfid     : zero signal; train only CFID-conditioned LayerNorms.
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
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = next(
    (candidate for candidate in (PACKAGE_ROOT, *PACKAGE_ROOT.parents)
     if (candidate / "data.py").is_file() and (candidate / "text_guided_crysformer.py").is_file()),
    PACKAGE_ROOT,
)
for import_root in (PROJECT_ROOT, PACKAGE_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from models.cfid_guided_crysformer import CFIDGuidedCrysformer

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

MODES = ("graph_only", "graph_cfid", "shuffled_cfid", "zero_cfid")
SPLIT_NAMES = ("train", "validation", "test")
EXPECTED_COUNTS = {"train": 60000, "validation": 5000, "test": 4239}


def load_root_data_module():
    """Load this repository's root data.py without colliding with data/ package."""
    path = PROJECT_ROOT / "data.py"
    if not path.is_file():
        raise FileNotFoundError(f"Expected graph data module at {path}")
    spec = importlib.util.spec_from_file_location("_cfid_crysformer_data", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import data module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DATA = load_root_data_module()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def save_json(value, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, default=str)


def parse_args():
    p = argparse.ArgumentParser("Frozen-graph CFID effect experiment on MEGNet")
    p.add_argument("--data_path", default="./data/megnet.json")
    p.add_argument("--split_file", default="./data/dataset_splits/actual_split_ids.json")
    p.add_argument("--graph_checkpoint", default="./checkpoints/checkpoint-299.pth")
    p.add_argument("--cfid_features", default="./data/cfid/megnet_cfid_nonchemical_1119_v2_standardized.npy",
                   help="Standardized CFID matrix [N,1119], generated using train-only statistics")
    p.add_argument("--cfid_ids", default="./data/cfid/megnet_cfid_nonchemical_1119_v2_ids.json")
    p.add_argument("--cfid_split_indices", default="./data/cfid/megnet_cfid_nonchemical_1119_v2_split_indices.json")
    p.add_argument("--cfid_manifest", default="./data/cfid/megnet_cfid_nonchemical_1119_v2_manifest.json")
    p.add_argument("--target", default="e_form")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--output_dir", default="./runs_cfid")
    p.add_argument("--run_name", default="")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--pin_memory", action="store_true", default=True)
    p.add_argument("--no_pin_memory", action="store_false", dest="pin_memory")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--progress_mininterval", type=float, default=1.0)
    p.add_argument("--max_train_batches", type=int, default=0,
                   help="Debug only: stop each training epoch after this many batches; 0 means full epoch")
    p.add_argument("--max_eval_batches", type=int, default=0,
                   help="Debug only: stop validation/test after this many batches; 0 means full split")

    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--edge_input_dim", type=int, default=80)
    p.add_argument("--triplet_input_dim", type=int, default=40)
    p.add_argument("--mlp_ratio", type=float, default=2.0)
    p.add_argument("--cfid_dim", type=int, default=1119)
    p.add_argument("--min_checkpoint_coverage", type=float, default=0.98)
    p.add_argument("--allow_data_hash_mismatch", action="store_true",
                   help="Allow a MEGNet JSON SHA256 mismatch; do not use for formal runs")
    p.add_argument("--skip_data_hash_check", action="store_true",
                   help="Skip hashing the large MEGNet JSON after an independent verification")
    p.add_argument("--skip_feature_finite_check", action="store_true",
                   help="Skip the full finite-value scan of the CFID matrix")
    return p.parse_args()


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


def load_split_ids(split_file: Path) -> Dict[str, List[str]]:
    with Path(split_file).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    aliases = {
        "train": ("train", "id_train"),
        "validation": ("validation", "val", "id_validation", "id_val"),
        "test": ("test", "id_test"),
    }
    splits = {}
    for canonical, candidates in aliases.items():
        key = next((candidate for candidate in candidates if candidate in payload), None)
        if key is None:
            raise KeyError(f"Split file has no key for {canonical}; tried {candidates}")
        values = payload[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f"Split {canonical} must be a non-empty list")
        if any(not isinstance(x, str) for x in values):
            raise TypeError(f"Split {canonical} contains a non-string material ID")
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate material IDs within {canonical} split")
        splits[canonical] = values

    sets = {name: set(ids) for name, ids in splits.items()}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = sets[left] & sets[right]
        if overlap:
            raise ValueError(f"Split overlap {left}/{right}: {len(overlap)} IDs; e.g. {next(iter(overlap))}")
    return splits


def validate_cfid_assets(args, require_features: bool):
    data_path = Path(args.data_path).expanduser().resolve()
    split_path = Path(args.split_file).expanduser().resolve()
    ids_path = Path(args.cfid_ids).expanduser().resolve()
    indices_path = Path(args.cfid_split_indices).expanduser().resolve()
    manifest_path = Path(args.cfid_manifest).expanduser().resolve()
    for path in (data_path, split_path, ids_path, indices_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    with ids_path.open("r", encoding="utf-8") as f:
        cfid_ids = json.load(f)
    with indices_path.open("r", encoding="utf-8") as f:
        saved_indices = json.load(f)
    splits = load_split_ids(split_path)

    if not isinstance(cfid_ids, list) or not cfid_ids:
        raise ValueError("CFID IDs file must contain a non-empty JSON list")
    if any(not isinstance(x, str) for x in cfid_ids):
        raise TypeError("CFID IDs must all be strings")
    if len(cfid_ids) != len(set(cfid_ids)):
        raise ValueError("Duplicate IDs found in CFID row-order file")

    expected_dim = int(manifest.get("retained_dimension", -1))
    if expected_dim != args.cfid_dim:
        raise ValueError(f"CLI cfid_dim={args.cfid_dim} != manifest retained_dimension={expected_dim}")
    if int(manifest.get("original_dimension", -1)) != 1557:
        raise ValueError("Unexpected CFID original_dimension in manifest")
    if manifest.get("removed_feature_group") != "mean_chemical":
        raise ValueError("Manifest does not identify mean_chemical as the removed feature group")
    if manifest.get("removed_feature_slice") != [0, 438]:
        raise ValueError(f"Unexpected removed_feature_slice: {manifest.get('removed_feature_slice')}")
    if manifest.get("retained_feature_slice") != [438, 1557]:
        raise ValueError(f"Unexpected retained_feature_slice: {manifest.get('retained_feature_slice')}")
    standardization = manifest.get("standardization", {})
    if standardization.get("method") != "z_score" or standardization.get("fit_split") != "train_only":
        raise ValueError("CFID manifest must describe train-only z-score standardization")

    expected_split_hash = manifest.get("split_sha256")
    actual_split_hash = sha256_file(split_path)
    if expected_split_hash and actual_split_hash != expected_split_hash:
        raise RuntimeError(
            f"Split SHA256 mismatch: manifest={expected_split_hash}, actual={actual_split_hash}"
        )

    data_hash = None
    if not args.skip_data_hash_check:
        data_hash = sha256_file(data_path)
        expected_data_hash = manifest.get("dataset_sha256")
        if expected_data_hash and data_hash != expected_data_hash:
            message = f"MEGNet dataset SHA256 mismatch: manifest={expected_data_hash}, actual={data_hash}"
            if not args.allow_data_hash_mismatch:
                raise RuntimeError(message + " (use --allow_data_hash_mismatch only for a documented variant)")
            logging.warning(message)

    split_union = set().union(*(set(v) for v in splits.values()))
    cfid_set = set(cfid_ids)
    if split_union != cfid_set:
        missing_from_cfid = sorted(split_union - cfid_set)[:10]
        extra_in_cfid = sorted(cfid_set - split_union)[:10]
        raise ValueError(
            "Split IDs and CFID IDs do not cover the same materials: "
            f"missing_from_cfid={missing_from_cfid}, extra_in_cfid={extra_in_cfid}"
        )

    observed = {name: len(splits[name]) for name in SPLIT_NAMES}
    if observed != EXPECTED_COUNTS:
        raise ValueError(f"Expected canonical split counts {EXPECTED_COUNTS}, got {observed}")

    id_to_row = {material_id: row for row, material_id in enumerate(cfid_ids)}
    derived_indices = {
        name: [id_to_row[material_id] for material_id in splits[name]]
        for name in SPLIT_NAMES
    }
    for name in SPLIT_NAMES:
        if name not in saved_indices:
            raise KeyError(f"CFID split-index file has no {name!r} entry")
        if derived_indices[name] != saved_indices[name]:
            raise ValueError(
                f"CFID row-index mismatch in {name}: derived IDs->rows do not equal saved split indices"
            )

    features = None
    feature_report = {"path": str(Path(args.cfid_features).expanduser().resolve()), "loaded": False}
    if require_features:
        feature_path = Path(args.cfid_features).expanduser().resolve()
        if not feature_path.is_file():
            raise FileNotFoundError(
                f"CFID feature matrix not found: {feature_path}. Expected standardized [N,1119] .npy"
            )
        features = np.load(feature_path, mmap_mode="r")
        expected_shape = (len(cfid_ids), args.cfid_dim)
        if tuple(features.shape) != expected_shape:
            raise ValueError(f"CFID feature shape {tuple(features.shape)} != expected {expected_shape}")
        if not np.issubdtype(features.dtype, np.floating):
            raise TypeError(f"CFID matrix must be floating point, got {features.dtype}")
        if not args.skip_feature_finite_check:
            bad = 0
            chunk_size = 4096
            for start in range(0, features.shape[0], chunk_size):
                block = np.asarray(features[start:start + chunk_size])
                bad += int((~np.isfinite(block)).sum())
                if bad:
                    break
            if bad:
                raise ValueError(f"CFID matrix contains non-finite values (at least {bad})")
        feature_report.update({
            "loaded": True,
            "shape": list(features.shape),
            "dtype": str(features.dtype),
            "finite_scan": not args.skip_feature_finite_check,
        })

    report = {
        "status": "passed",
        "dataset_path": str(data_path),
        "dataset_sha256": data_hash,
        "split_path": str(split_path),
        "split_sha256": actual_split_hash,
        "cfid_ids_path": str(ids_path),
        "cfid_split_indices_path": str(indices_path),
        "cfid_manifest_path": str(manifest_path),
        "cfid_rows": len(cfid_ids),
        "cfid_dimension": args.cfid_dim,
        "split_counts": {name: len(splits[name]) for name in SPLIT_NAMES},
        "split_ids_unique_and_disjoint": True,
        "split_union_equals_cfid_ids": True,
        "saved_split_indices_match_id_lookup": True,
        "feature_matrix": feature_report,
        "standardization": standardization,
        "row_order": manifest.get("row_order"),
    }
    return splits, cfid_ids, id_to_row, features, report


def make_derangement(material_ids: List[str], seed: int) -> Dict[str, str]:
    """Build a deterministic within-split derangement (no ID maps to itself)."""
    if len(material_ids) < 2:
        raise ValueError("Need at least two samples to construct shuffled CFID mapping")
    rng = np.random.default_rng(seed)
    permuted = [material_ids[i] for i in rng.permutation(len(material_ids))]
    return {
        permuted[i]: permuted[(i + 1) % len(permuted)]
        for i in range(len(permuted))
    }


class CFIDCrystalDataset(DATA.CrystalDataset):
    """DGL crystal dataset augmented with an ID-aligned CFID row."""

    def __init__(self, material_ids, records, *, cfid_features, id_to_row,
                 mode: str, split_name: str, seed: int, cfid_dim: int):
        super().__init__(material_ids, records)
        self.cfid_features = cfid_features
        self.id_to_row = id_to_row
        self.mode = mode
        self.split_name = split_name
        self.cfid_dim = int(cfid_dim)
        self.cfid_source_id = {}
        if mode == "shuffled_cfid":
            self.cfid_source_id = make_derangement(material_ids, seed)

    def __getitem__(self, index):
        inputs, target = super().__getitem__(index)
        material_id = self.material_ids[index]
        inputs["cfid_mode"] = self.mode
        if self.mode in {"graph_cfid", "shuffled_cfid"}:
            source_id = self.cfid_source_id.get(material_id, material_id)
            row = self.id_to_row[source_id]
            vector = np.array(self.cfid_features[row], dtype=np.float32, copy=True)
            inputs["cfid_embedding"] = torch.from_numpy(vector)
        elif self.mode == "zero_cfid":
            inputs["cfid_embedding"] = torch.zeros(self.cfid_dim, dtype=torch.float32)
        return inputs, target, material_id

    def collate(self, samples):
        import dgl
        inputs, labels, material_ids = zip(*samples)
        graphs, line_graphs = zip(*(item["graph_input"] for item in inputs))
        batch = {
            "graph_input": [dgl.batch(graphs), dgl.batch(line_graphs)],
            "cfid_mode": self.mode,
        }
        if self.mode in {"graph_cfid", "shuffled_cfid", "zero_cfid"}:
            batch["cfid_embedding"] = torch.stack([item["cfid_embedding"] for item in inputs])
        return batch, torch.stack(labels), list(material_ids)

    def collect(self):
        return self.collate


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict", "model_state_dict", "net"):
            value = checkpoint.get(key)
            if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
                return value
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint
    raise ValueError("Cannot locate a tensor state_dict in the graph checkpoint")


def is_cfid_adapter_key(key: str) -> bool:
    return (
        key.startswith("cfid_proj.")
        or ".cfid_cross_attn_node." in key
        or ".cfid_cross_attn_edge." in key
        or ".norm_cfid_node." in key
        or ".norm_cfid_edge." in key
    )


def load_graph_checkpoint(model, checkpoint_path: Path, min_numel_coverage: float = 0.98):
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    source = extract_state_dict(checkpoint)
    normalized_source = {}
    for key, value in source.items():
        while key.startswith("module."):
            key = key[len("module."):]
        normalized_source[key] = value
    source = normalized_source
    target = model.state_dict()
    matched, shape_mismatch, unexpected = {}, [], []
    for key, value in source.items():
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

    expected_graph_keys = [key for key in target if not is_cfid_adapter_key(key)]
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
        "source_tensor_count": len(source),
        "matched_tensor_count": len(matched),
        "expected_graph_tensor_count": len(expected_graph_keys),
        "matched_graph_tensor_count": len(matched_graph_keys),
        "graph_numel_coverage": coverage,
        "missing_graph_keys": missing,
        "shape_mismatch": shape_mismatch,
        "unexpected_source_keys": unexpected[:100],
        "checkpoint_args": args_meta,
    }
    if coverage < min_numel_coverage:
        raise RuntimeError(
            f"Graph checkpoint coverage {coverage:.4%} is below required "
            f"{min_numel_coverage:.2%}; inspect checkpoint_load_report.json"
        )
    model.load_state_dict(matched, strict=False)
    return report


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


def run_epoch(model, loader, device, *, optimizer=None, scaler=None, amp=False,
              grad_clip=1.0, epoch=0, total_epochs=1, warmup_epochs=0,
              base_lr=1e-4, phase="eval", progress_mininterval=1.0,
              max_batches=0):
    training = optimizer is not None
    model.train(training)
    predictions_all, targets_all, ids_all = [], [], []
    total_loss = 0.0
    total_abs = 0.0
    total_n = 0
    started = time.perf_counter()
    current_lr = set_epoch_lr(
        optimizer, base_lr, epoch, total_epochs, warmup_epochs
    ) if training else None

    iterator = loader
    if tqdm is not None:
        iterator = tqdm(
            loader, desc=phase, dynamic_ncols=True, leave=False,
            mininterval=max(0.1, float(progress_mininterval)),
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
                    outputs = model(inputs)
                    loss = torch.nn.functional.mse_loss(outputs, targets)
            else:
                outputs = model(inputs)
                loss = torch.nn.functional.mse_loss(outputs, targets)

        if training:
            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], grad_clip
                    )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], grad_clip
                    )
                optimizer.step()

        batch_n = int(targets.shape[0])
        total_loss += float(loss.detach().item()) * batch_n
        total_abs += float((outputs.detach() - targets).abs().sum().item())
        total_n += batch_n
        predictions_all.append(outputs.detach().float().cpu())
        targets_all.append(targets.detach().float().cpu())
        ids_all.extend(material_ids)
        if tqdm is not None:
            iterator.set_postfix({
                "mse": f"{total_loss / max(total_n, 1):.5f}",
                "mae": f"{total_abs / max(total_n, 1):.5f}",
                **({"lr": f"{current_lr:.2e}"} if current_lr is not None else {}),
            })
        if max_batches > 0 and batch_index >= max_batches:
            break

    if not predictions_all:
        raise RuntimeError(f"No batches were processed during phase={phase}")
    pred = torch.cat(predictions_all, dim=0)
    target = torch.cat(targets_all, dim=0)
    diff = pred - target
    mse = float((diff ** 2).mean().item())
    metrics = {
        "loss": total_loss / max(total_n, 1),
        "mse": mse,
        "mae": float(diff.abs().mean().item()),
        "rmse": float(math.sqrt(mse)),
        "n": int(total_n),
        "seconds": float(time.perf_counter() - started),
        "samples_per_second": float(total_n / max(time.perf_counter() - started, 1e-9)),
    }
    if current_lr is not None:
        metrics["lr"] = float(current_lr)
    return metrics, pred, target, ids_all


def append_history(path: Path, row: dict, write_header: bool):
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


def build_logger(run_dir: Path):
    logger = logging.getLogger(f"cfid_{run_dir.name}_{os.getpid()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    console_handler = logging.StreamHandler(sys.stdout)
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def main():
    args = parse_args()
    set_seed(args.seed, args.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or f"{args.mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(args.output_dir).expanduser().resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = build_logger(run_dir)
    save_json(vars(args), run_dir / "args.json")

    require_features = args.mode in {"graph_cfid", "shuffled_cfid"}
    splits, cfid_ids, id_to_row, cfid_features, alignment_report = validate_cfid_assets(
        args, require_features=require_features
    )
    save_json(alignment_report, run_dir / "data_alignment_report.json")
    logger.info("CFID alignment checks passed: rows=%d dim=%d splits=%s",
                len(cfid_ids), args.cfid_dim, alignment_report["split_counts"])

    logger.info("Loading MEGNet records from %s", Path(args.data_path).resolve())
    records = DATA.read_megnet(args.data_path, targets=(args.target,))
    dataset_ids = set(records)
    split_ids = set().union(*(set(v) for v in splits.values()))
    if dataset_ids != split_ids:
        raise ValueError(
            "MEGNet record IDs differ from split IDs: "
            f"missing_records={len(split_ids - dataset_ids)}, extra_records={len(dataset_ids - split_ids)}"
        )
    logger.info("Loaded %d MEGNet records; target=%s", len(records), args.target)

    seed_offsets = {"train": 101, "validation": 211, "test": 307}
    datasets = {}
    for split_name in SPLIT_NAMES:
        datasets[split_name] = CFIDCrystalDataset(
            splits[split_name], records,
            cfid_features=cfid_features,
            id_to_row=id_to_row,
            mode=args.mode,
            split_name=split_name,
            seed=args.seed + seed_offsets[split_name],
            cfid_dim=args.cfid_dim,
        )

    train_loader = DataLoader(
        datasets["train"], batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=args.pin_memory,
        drop_last=True, collate_fn=datasets["train"].collect(),
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        datasets["validation"], batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=args.pin_memory,
        drop_last=False, collate_fn=datasets["validation"].collect(),
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        datasets["test"], batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=args.pin_memory,
        drop_last=False, collate_fn=datasets["test"].collect(),
        persistent_workers=args.num_workers > 0,
    )

    model = CFIDGuidedCrysformer(
        targets=[args.target], depth=args.depth,
        edge_input_dim=args.edge_input_dim,
        triplet_input_dim=args.triplet_input_dim,
        embed_dim=args.embed_dim, num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio, cfid_dim=args.cfid_dim,
    )
    checkpoint_report = load_graph_checkpoint(
        model, args.graph_checkpoint,
        min_numel_coverage=args.min_checkpoint_coverage,
    )
    save_json(checkpoint_report, run_dir / "checkpoint_load_report.json")
    logger.info("Graph checkpoint loaded: coverage=%.4f%% sha256=%s",
                checkpoint_report["graph_numel_coverage"] * 100,
                checkpoint_report["checkpoint_sha256"])

    freeze_report = model.freeze_graph_backbone(args.mode)
    save_json(freeze_report, run_dir / "freeze_report.json")
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    logger.info("Mode=%s | device=%s | trainable_parameters=%d", args.mode, device, n_trainable)
    if args.mode != "graph_only" and n_trainable == 0:
        raise RuntimeError(f"Mode {args.mode} unexpectedly has no trainable parameters")

    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    optimizer = None
    if args.mode != "graph_only":
        optimizer = torch.optim.AdamW(
            trainable, lr=args.lr, weight_decay=args.weight_decay,
            betas=(0.9, 0.999),
        )

    logger.info("Start experiment: train=%d validation=%d test=%d",
                len(datasets["train"]), len(datasets["validation"]), len(datasets["test"]))
    best_val = float("inf")
    best_epoch = -1
    stale_epochs = 0
    history_path = run_dir / "epoch_metrics.csv"
    training_started = time.perf_counter()

    if args.mode == "graph_only":
        val_metrics, _, _, _ = run_epoch(
            model, val_loader, device, phase="frozen graph validation",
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
            "dataset_sha256": alignment_report["dataset_sha256"],
            "split_sha256": alignment_report["split_sha256"],
            "freeze_report": freeze_report,
        }, run_dir / "best.pt")
        append_history(history_path, {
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
        }, write_header=True)
        logger.info("Frozen graph validation: MAE=%.6f RMSE=%.6f",
                    val_metrics["mae"], val_metrics["rmse"])
    else:
        for epoch in range(args.epochs):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            epoch_started = time.perf_counter()
            train_metrics, _, _, _ = run_epoch(
                model, train_loader, device, optimizer=optimizer, scaler=scaler,
                amp=amp_enabled, grad_clip=args.grad_clip, epoch=epoch,
                total_epochs=args.epochs, warmup_epochs=args.warmup_epochs,
                base_lr=args.lr, phase=f"train {epoch + 1}/{args.epochs}",
                progress_mininterval=args.progress_mininterval,
                max_batches=args.max_train_batches,
            )
            val_metrics, _, _, _ = run_epoch(
                model, val_loader, device, phase=f"valid {epoch + 1}/{args.epochs}",
                progress_mininterval=args.progress_mininterval,
                max_batches=args.max_eval_batches,
            )
            improved = val_metrics["mae"] < best_val - args.min_delta
            if improved:
                best_val = val_metrics["mae"]
                best_epoch = epoch + 1
                stale_epochs = 0
                atomic_torch_save({
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "epoch": best_epoch,
                    "best_val_mae": best_val,
                    "args": vars(args),
                    "graph_checkpoint_sha256": checkpoint_report["checkpoint_sha256"],
                    "dataset_sha256": alignment_report["dataset_sha256"],
                    "split_sha256": alignment_report["split_sha256"],
                    "freeze_report": freeze_report,
                }, run_dir / "best.pt")
                logger.info("NEW BEST | epoch=%d | val MAE=%.8f", best_epoch, best_val)
            else:
                stale_epochs += 1

            epoch_seconds = time.perf_counter() - epoch_started
            peak_memory = (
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
                "gpu_peak_memory_gb": peak_memory,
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
                train_metrics["samples_per_second"], peak_memory,
            )
            if args.patience > 0 and stale_epochs >= args.patience:
                logger.info("EARLY STOP | no validation MAE improvement for %d epochs", args.patience)
                break

    if best_epoch < 0:
        raise RuntimeError("No valid best checkpoint was produced")

    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"], strict=True)
    model.to(device)
    test_metrics, predictions, targets, test_ids = run_epoch(
        model, test_loader, device, phase="final test",
        progress_mininterval=args.progress_mininterval,
        max_batches=args.max_eval_batches,
    )
    test_metrics.update({
        "dataset_family": "MEGNet",
        "mode": args.mode,
        "best_epoch": best_epoch,
        "best_val_mae": best_val,
        "target": args.target,
        "n_test": int(test_metrics["n"]),
        "test_split_size": len(datasets["test"]),
        "graph_checkpoint_sha256": checkpoint_report["checkpoint_sha256"],
        "cfid_dimension": args.cfid_dim,
        "freeze_policy": freeze_report["policy"],
        "graph_frozen_parameters": freeze_report["graph_frozen_parameters"],
        "cfid_adapter_trainable_parameters": freeze_report["cfid_adapter_trainable_parameters"],
        "cfid_adapter_frozen_parameters": freeze_report["cfid_adapter_frozen_parameters"],
        "regression_head_frozen": freeze_report["regression_head_frozen"],
        "debug_max_train_batches": args.max_train_batches,
        "debug_max_eval_batches": args.max_eval_batches,
    })
    save_json(test_metrics, run_dir / "test_metrics.json")

    prediction_path = run_dir / "test_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["mp_id", "target", "prediction", "absolute_error"]
        )
        writer.writeheader()
        for i, material_id in enumerate(test_ids):
            target_value = float(targets[i].reshape(-1)[0].item())
            pred_value = float(predictions[i].reshape(-1)[0].item())
            writer.writerow({
                "mp_id": material_id,
                "target": target_value,
                "prediction": pred_value,
                "absolute_error": abs(pred_value - target_value),
            })

    summary = {
        "dataset_family": "MEGNet",
        "mode": args.mode,
        "best_epoch": best_epoch,
        "best_val_mae": best_val,
        "test_metrics": test_metrics,
        "run_directory": str(run_dir),
        "graph_checkpoint_sha256": checkpoint_report["checkpoint_sha256"],
        "dataset_sha256": alignment_report["dataset_sha256"],
        "split_sha256": alignment_report["split_sha256"],
        "total_training_seconds": time.perf_counter() - training_started,
    }
    save_json(summary, run_dir / "run_summary.json")
    logger.info(
        "FINISHED %s | test MAE=%.6f eV/atom RMSE=%.6f eV/atom MSE=%.8f | best epoch=%d",
        args.mode, test_metrics["mae"], test_metrics["rmse"],
        test_metrics["mse"], best_epoch,
    )
    logger.info("Saved run artifacts under %s", run_dir)


if __name__ == "__main__":
    main()
