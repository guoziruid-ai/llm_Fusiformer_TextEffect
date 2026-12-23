#!/usr/bin/env python3
"""Train one controlled text-modality ablation on MP 2018.6.1.

This MP-specific entrypoint leaves train_text_effect.py (JARVIS) untouched.
It writes every run beneath runs_mp/ by default and validates the canonical
60,000 / 5,000 / 4,239 split with split seed 123 unless explicitly disabled.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.mp_dataset import collate_crystals, load_split_datasets
from utils.checkpoint import load_graph_checkpoint, save_json, sha256_file
from utils.reproducibility import set_seed

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm is optional; epoch summaries still work without it.
    tqdm = None

MODES = ("graph_only", "graph_text", "shuffled_text", "zero_text")
DEFAULT_TEXT_CACHE = "./data/text_cache/mp65413_modernbert_meanpool_fp16.npy"


def parse_args():
    p = argparse.ArgumentParser("Fusiformer frozen text-effect experiment on MP 2018.6.1")
    p.add_argument("--data_path", default="./data/dataset_mp2018_formation_energy_robocrys.json")
    p.add_argument("--split_file", default="./splits/mp2018_65413_seed42.json")
    p.add_argument("--graph_checkpoint", default="./checkpoints/checkpoint-299.pth")
    p.add_argument("--text_encoder_path", default="/root/models/ModernBERT-base",
                   help="Local ModernBERT directory; used for online encoding or cache identity validation")
    p.add_argument("--text_hidden_size", type=int, default=768)
    p.add_argument("--text_cache_path", default=DEFAULT_TEXT_CACHE,
                   help="ID-aligned [N,768] ModernBERT pooled cache; set empty string for online encoding")
    p.add_argument("--online_text_encoding", action="store_true",
                   help="Disable the offline cache and run frozen ModernBERT in every forward pass")
    p.add_argument("--target", default="e_form")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--output_dir", default="./runs_mp/mp65413_text_effect")
    p.add_argument("--run_name", default="")

    # Keep these equal across all four ablations.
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
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--progress_mininterval", type=float, default=1.0,
                   help="Minimum seconds between tqdm batch progress refreshes")

    # Graph dimensions are fixed to the supplied pure-graph Crysformer config.
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--edge_input_dim", type=int, default=80)
    p.add_argument("--triplet_input_dim", type=int, default=40)
    p.add_argument("--mlp_ratio", type=float, default=2.0)
    p.add_argument("--text_max_length", type=int, default=512)
    p.add_argument("--cutoff", type=float, default=8.0)
    p.add_argument("--max_neighbors", type=int, default=12)
    p.add_argument("--min_checkpoint_coverage", type=float, default=0.98)
    p.add_argument("--allow_data_hash_mismatch", action="store_true")
    p.add_argument("--allow_noncanonical_split", action="store_true",
                   help="Allow a user-defined noncanonical split; use only with a documented split manifest.")
    p.add_argument("--allow_partial_split", action="store_true",
                   help="Allow a subset-only split for smoke tests; formal experiments should not use this.")
    return p.parse_args()


class TeeStream:
    """Mirror terminal output to a UTF-8 log file without breaking tqdm."""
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


def setup_logger(run_dir):
    global _LOG_FILE_STREAM
    _LOG_FILE_STREAM = (Path(run_dir) / "train.log").open("a", encoding="utf-8", buffering=1)
    # Redirect both stdout and stderr before creating the handler so structured
    # logs, tqdm updates, warnings and Python tracebacks all reach train.log.
    sys.stdout = TeeStream(sys.__stdout__, _LOG_FILE_STREAM)
    sys.stderr = TeeStream(sys.__stderr__, _LOG_FILE_STREAM)

    logger = logging.getLogger(f"text_effect_{Path(run_dir).name}_{os.getpid()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)
    return logger


def infer_text_hidden_size(model_path, fallback):
    if not model_path:
        return int(fallback)
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    model_type = str(getattr(config, "model_type", "")).lower()
    if "modernbert" not in model_type and "modernbert" not in Path(model_path).name.lower():
        raise ValueError(
            f"Expected ModernBERT, got model_type={model_type!r} from {model_path}"
        )
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(config, "d_model", None)
    if hidden_size is None:
        raise ValueError("Cannot infer text hidden size from AutoConfig; set --text_hidden_size")
    return int(hidden_size)


def load_tokenizer(model_path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError("Tokenizer has no pad/eos/unk token to use for padding")
    return tokenizer


def move_to_device(value, device):
    if isinstance(value, dict):
        return {k: move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(v, device) for v in value)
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


def run_epoch(model, loader, device, *, optimizer=None, scaler=None, amp=False,
              grad_clip=1.0, epoch=0, total_epochs=1, warmup_epochs=0,
              base_lr=1e-4, phase="train", progress_mininterval=1.0):
    training = optimizer is not None
    model.train(training)
    all_pred, all_target = [], []
    total_loss = 0.0
    total_abs_error = 0.0
    total_n = 0
    start_time = time.perf_counter()
    current_lr = set_epoch_lr(
        optimizer, base_lr, epoch, total_epochs, warmup_epochs
    ) if training else None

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

    for batch_index, (inputs, targets, _metadata) in enumerate(iterator, start=1):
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
        batch_abs = float((predictions.detach() - targets).abs().sum().item())
        total_loss += float(loss.detach().item()) * batch_n
        total_abs_error += batch_abs
        total_n += batch_n
        all_pred.append(predictions.detach().float().cpu())
        all_target.append(targets.detach().float().cpu())

        if tqdm is not None:
            iterator.set_postfix({
                "mse": f"{total_loss / max(total_n, 1):.4f}",
                "mae": f"{total_abs_error / max(total_n, 1):.4f}",
                **({"lr": f"{current_lr:.2e}"} if current_lr is not None else {}),
            })

    predictions = torch.cat(all_pred, dim=0)
    targets = torch.cat(all_target, dim=0)
    metrics = aggregate_metrics(predictions, targets)
    metrics["loss"] = total_loss / max(total_n, 1)
    metrics["seconds"] = time.perf_counter() - start_time
    metrics["samples_per_second"] = total_n / max(metrics["seconds"], 1e-9)
    if current_lr is not None:
        metrics["lr"] = current_lr
    return metrics, predictions, targets


def append_history(path, row, write_header=False):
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


def atomic_torch_save(payload, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def validate_mp_split_manifest(split_path, allow_noncanonical=False):
    """Validate the canonical MEGNet MP2018 split before loading crystal graphs."""
    with Path(split_path).expanduser().open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    required = ("train_ids", "val_ids", "test_ids")
    if any(not isinstance(manifest.get(key), list) for key in required):
        raise ValueError("MP split manifest must contain train_ids, val_ids and test_ids arrays")
    counts = tuple(len(manifest[key]) for key in required)
    if len(set(manifest[key][i] for key in required for i in range(len(manifest[key])))) != sum(counts):
        raise ValueError("MP split manifest contains duplicate/overlapping material IDs")
    if allow_noncanonical:
        print(f"[WARNING] Noncanonical MP split explicitly allowed: {counts}; seed={manifest.get('seed')}", flush=True)
        return manifest

    expected = (60000, 5000, 4239)
    if counts != expected:
        raise ValueError(
            f"Formal MP2018 experiment requires split counts {expected}, got {counts}. "
            "Use a canonical split, or pass --allow_noncanonical_split for a documented custom split."
        )
    if int(manifest.get("seed", -1)) != 123:
        raise ValueError(
            f"Formal MP2018 split seed must be 123, got {manifest.get('seed')!r}."
        )
    if int(manifest.get("valid_count", sum(counts))) != sum(expected):
        raise ValueError("MP split manifest valid_count does not match 69,239 canonical records")
    split_rule = str(manifest.get("split_rule", ""))
    if split_rule and "original MEGNet JSON order" not in split_rule:
        raise ValueError(
            "Split manifest split_rule does not identify the original MEGNet order-based split. "
            "Verify it before formal training."
        )
    return manifest


def main():
    args = parse_args()
    # Import DGL-backed model only after argparse has handled --help.
    from models.text_guided_crysformer import TextGuidedCrysformer

    if args.mode in {"graph_text", "shuffled_text"} and not args.text_encoder_path:
        raise ValueError(f"--text_encoder_path is required for mode={args.mode}")
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("epochs/batch_size must be positive and num_workers >= 0")
    if args.depth != 6 or args.embed_dim != 128 or args.num_heads != 8:
        print("WARNING: model dimensions differ from supplied graph checkpoint defaults (6/128/8).", flush=True)

    split_preflight = validate_mp_split_manifest(
        args.split_file, allow_noncanonical=args.allow_noncanonical_split
    )
    set_seed(args.seed, deterministic=args.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_text = args.mode in {"graph_text", "shuffled_text"}
    cache_path = None
    if use_text and not args.online_text_encoding and str(args.text_cache_path).strip():
        cache_path = str(Path(args.text_cache_path).expanduser().resolve())

    run_name = args.run_name or f"{args.mode}_seed{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(args.output_dir).expanduser().resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    logger = setup_logger(run_dir)
    started = time.perf_counter()

    logger.info("=" * 76)
    logger.info("FUSIFORMER MP2018 TEXT EFFECT EXPERIMENT")
    logger.info("Dataset family: MP 2018.6.1 | canonical split seed=%s | split counts=%s",
                split_preflight.get("seed"),
                (len(split_preflight["train_ids"]), len(split_preflight["val_ids"]), len(split_preflight["test_ids"])))
    logger.info("Run directory: %s", run_dir)
    logger.info("Mode=%s | device=%s | target=%s | seed=%d", args.mode, device, args.target, args.seed)
    logger.info("Dataset: %s", Path(args.data_path).expanduser().resolve())
    logger.info("Split: %s", Path(args.split_file).expanduser().resolve())
    logger.info("Graph checkpoint: %s", Path(args.graph_checkpoint).expanduser().resolve())
    logger.info("Text input: %s", f"offline cache {cache_path}" if cache_path else ("online ModernBERT" if use_text else "not used by this mode"))

    config_payload = vars(args).copy()
    config_payload["resolved_text_cache_path"] = cache_path
    config_payload["resolved_run_dir"] = str(run_dir)
    save_json(config_payload, run_dir / "config.json")

    data_started = time.perf_counter()
    tokenizer = load_tokenizer(args.text_encoder_path) if use_text and cache_path is None else None
    (train_set, val_set, test_set), split_manifest, data_report = load_split_datasets(
        args.data_path, args.split_file, args.target, args.mode,
        tokenizer=tokenizer, text_max_length=args.text_max_length,
        cutoff=args.cutoff, max_neighbors=args.max_neighbors,
        shuffle_seed=args.seed,
        allow_data_hash_mismatch=args.allow_data_hash_mismatch,
        text_cache_path=cache_path,
        text_encoder_path=args.text_encoder_path if cache_path else None,
        require_full_coverage=not args.allow_partial_split,
    )
    save_json(split_manifest, run_dir / "split_manifest.json")
    save_json(data_report, run_dir / "data_report.json")
    logger.info(
        "Dataset ready: raw=%s valid=%s train/val/test=%s/%s/%s | load_time=%.1fs",
        f"{data_report['raw_count']:,}", f"{data_report['valid_count']:,}",
        f"{len(train_set):,}", f"{len(val_set):,}", f"{len(test_set):,}",
        time.perf_counter() - data_started,
    )
    if data_report.get("text_cache"):
        cache_info = data_report["text_cache"]
        logger.info(
            "Text cache loaded: %s | shape=%s dtype=%s pooling=%s",
            cache_info["cache_path"], cache_info["shape"],
            cache_info["dtype"], cache_info["pooling"],
        )

    if cache_path:
        text_hidden_size = int(data_report["text_cache"]["hidden_size"])
        use_text_encoder = False
    elif use_text:
        text_hidden_size = infer_text_hidden_size(args.text_encoder_path, args.text_hidden_size)
        use_text_encoder = True
    else:
        text_hidden_size = int(args.text_hidden_size)
        use_text_encoder = False

    pin_memory = device.type == "cuda"
    collate_fn = partial(collate_crystals, text_mode=args.mode)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_memory,
        drop_last=False, collate_fn=collate_fn, generator=generator,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory,
        drop_last=False, collate_fn=collate_fn,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory,
        drop_last=False, collate_fn=collate_fn,
        persistent_workers=args.num_workers > 0,
    )
    logger.info(
        "Loaders ready: batch_size=%d workers=%d train_batches=%d val_batches=%d test_batches=%d",
        args.batch_size, args.num_workers, len(train_loader), len(val_loader), len(test_loader),
    )

    model_started = time.perf_counter()
    model = TextGuidedCrysformer(
        targets=[args.target], depth=args.depth,
        edge_input_dim=args.edge_input_dim,
        triplet_input_dim=args.triplet_input_dim,
        embed_dim=args.embed_dim, num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        text_hidden_size=text_hidden_size,
        text_encoder_path=args.text_encoder_path or None,
        load_text_encoder=use_text_encoder,
        freeze_text_encoder=True,
    )
    checkpoint_report = load_graph_checkpoint(
        model, args.graph_checkpoint,
        min_numel_coverage=args.min_checkpoint_coverage,
    )
    save_json(checkpoint_report, run_dir / "checkpoint_load_report.json")
    ckpt_targets = checkpoint_report.get("checkpoint_args", {}).get("targets")
    if ckpt_targets and args.target not in ckpt_targets:
        raise ValueError(
            f"Graph checkpoint was trained for targets={ckpt_targets}, but requested {args.target}"
        )
    model.to(device)
    logger.info(
        "Model ready in %.1fs | graph checkpoint coverage=%.4f%% | matched graph tensors=%s/%s",
        time.perf_counter() - model_started,
        checkpoint_report["graph_numel_coverage"] * 100.0,
        checkpoint_report["matched_graph_tensor_count"],
        checkpoint_report["expected_graph_tensor_count"],
    )

    # The supplied pure-graph checkpoint is the fixed structural reference.
    # Freeze every checkpoint-initialized parameter (including regression_head)
    # and train only modules newly introduced for text conditioning.
    freeze_report = model.freeze_graph_backbone(mode=args.mode)
    save_json(freeze_report, run_dir / "freeze_report.json")
    logger.info(
        "Freeze policy: graph frozen=%s (%s params) | text adapters trainable=%s / frozen=%s params | "
        "online text encoder frozen=%s params | regression_head frozen=%s",
        True,
        f"{freeze_report['graph_frozen_parameters']:,}",
        f"{freeze_report['text_adapter_trainable_parameters']:,}",
        f"{freeze_report['text_adapter_frozen_parameters']:,}",
        f"{freeze_report['online_text_encoder_frozen_parameters']:,}",
        freeze_report["regression_head_frozen"],
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    unexpected_trainable = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and not model._is_text_adapter_parameter(name)
    ]
    if unexpected_trainable:
        raise RuntimeError(
            "Freeze-policy violation: non-text parameters remain trainable: "
            + ", ".join(unexpected_trainable[:20])
        )
    if args.mode != "graph_only" and not trainable:
        raise RuntimeError("No trainable parameters found")
    if args.mode == "graph_only" and trainable:
        raise RuntimeError("graph_only must be fully frozen and evaluation-only")
    optimizer = (
        torch.optim.AdamW(
            trainable, lr=args.lr, weight_decay=args.weight_decay,
            betas=(0.9, 0.999),
        )
        if trainable else None
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    n_trainable = sum(p.numel() for p in trainable)
    n_encoder = sum(p.numel() for p in model.text_encoder.parameters()) if model.text_encoder is not None else 0
    logger.info(
        "Trainable parameters: %s | frozen online encoder parameters: %s",
        f"{n_trainable:,}", f"{n_encoder:,}",
    )
    logger.info("AMP=%s | pin_memory=%s | text_max_length=%d", amp_enabled, pin_memory, args.text_max_length)

    best_val = float("inf")
    best_epoch = -1
    stale_epochs = 0
    history_path = run_dir / "epoch_metrics.csv"
    training_started = time.perf_counter()

    if args.mode == "graph_only":
        # F0 is the frozen pretrained pure-graph checkpoint, not a fine-tuning
        # run. Evaluate it as-is so it is a valid fixed structural baseline.
        logger.info("F0 frozen graph baseline: evaluation only; no optimizer or parameter updates.")
        val_metrics, _, _ = run_epoch(
            model, val_loader, device, amp=False,
            phase="frozen graph validation",
            progress_mininterval=args.progress_mininterval,
        )
        best_val = val_metrics["mae"]
        best_epoch = 0
        compact_state = {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
            if not key.startswith("text_encoder.")
        }
        atomic_torch_save({
            "model": compact_state,
            "epoch": 0,
            "best_val_mae": best_val,
            "args": vars(args),
            "graph_checkpoint_sha256": checkpoint_report["checkpoint_sha256"],
            "dataset_sha256": split_manifest["dataset_sha256"],
            "split_file_sha256": sha256_file(args.split_file),
            "text_cache": data_report.get("text_cache"),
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
        logger.info(
            "FROZEN GRAPH BASELINE | val MSE=%.6f MAE=%.6f RMSE=%.6f | "
            "checkpoint unchanged | best_epoch=0",
            val_metrics["loss"], val_metrics["mae"], val_metrics["rmse"],
        )
    else:
        for epoch in range(args.epochs):
            epoch_started = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            logger.info("----- Epoch %03d/%03d -----", epoch + 1, args.epochs)
            train_metrics, _, _ = run_epoch(
                model, train_loader, device, optimizer=optimizer, scaler=scaler,
                amp=args.amp, grad_clip=args.grad_clip, epoch=epoch,
                total_epochs=args.epochs, warmup_epochs=args.warmup_epochs,
                base_lr=args.lr, phase=f"train {epoch + 1}/{args.epochs}",
                progress_mininterval=args.progress_mininterval,
            )
            val_metrics, _, _ = run_epoch(
                model, val_loader, device, amp=False,
                phase=f"valid {epoch + 1}/{args.epochs}",
                progress_mininterval=args.progress_mininterval,
            )
            improved = val_metrics["mae"] < best_val - args.min_delta
            if improved:
                best_val = val_metrics["mae"]
                best_epoch = epoch + 1
                stale_epochs = 0
                # Frozen graph and encoder weights are retained in the compact
                # model state for reproducibility; the external text cache is
                # referenced by metadata, not embedded in the checkpoint.
                compact_state = {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                    if not key.startswith("text_encoder.")
                }
                atomic_torch_save({
                    "model": compact_state,
                    "epoch": best_epoch,
                    "best_val_mae": best_val,
                    "args": vars(args),
                    "graph_checkpoint_sha256": checkpoint_report["checkpoint_sha256"],
                    "dataset_sha256": split_manifest["dataset_sha256"],
                    "split_file_sha256": sha256_file(args.split_file),
                    "text_cache": data_report.get("text_cache"),
                    "freeze_report": freeze_report,
                }, run_dir / "best.pt")
                logger.info("NEW BEST | epoch=%d | validation MAE=%.8f", best_epoch, best_val)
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
                train_metrics["loss"], train_metrics["mae"], train_metrics["rmse"],
                val_metrics["loss"], val_metrics["mae"], val_metrics["rmse"],
                best_val, best_epoch, epoch_seconds,
                train_metrics["samples_per_second"], peak_memory_gb,
            )
            if args.patience > 0 and stale_epochs >= args.patience:
                logger.info("EARLY STOP | validation MAE did not improve for %d epochs", args.patience)
                break

    if best_epoch < 0:
        raise RuntimeError("Training finished without a valid best checkpoint")

    logger.info("Loading best checkpoint for final test evaluation: %s", run_dir / "best.pt")
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(best["model"], strict=False)
    unexpected_missing = [k for k in incompatible.missing_keys if not k.startswith("text_encoder.")]
    if unexpected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Best checkpoint does not match the instantiated model: "
            f"missing={unexpected_missing[:10]}, unexpected={incompatible.unexpected_keys[:10]}"
        )
    model.to(device)
    test_metrics, predictions, targets = run_epoch(
        model, test_loader, device, amp=False, phase="final test",
        progress_mininterval=args.progress_mininterval,
    )
    test_metrics.update({
        "dataset_family": "MP2018.6.1",
        "mode": args.mode, "best_epoch": best_epoch,
        "best_val_mae": best_val, "target": args.target,
        "n_test": len(test_set),
        "freeze_policy": freeze_report["policy"],
        "graph_frozen_parameters": freeze_report["graph_frozen_parameters"],
        "text_adapter_trainable_parameters": freeze_report["text_adapter_trainable_parameters"],
        "text_adapter_frozen_parameters": freeze_report["text_adapter_frozen_parameters"],
        "regression_head_frozen": freeze_report["regression_head_frozen"],
    })
    save_json(test_metrics, run_dir / "test_metrics.json")

    prediction_path = run_dir / "test_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["mp_id", "formula", "target", "prediction", "absolute_error"]
        )
        writer.writeheader()
        for i, material_id in enumerate(test_set.split_ids):
            record = test_set.records[material_id]
            target_value = float(targets[i].reshape(-1)[0].item())
            pred_value = float(predictions[i].reshape(-1)[0].item())
            writer.writerow({
                "mp_id": material_id,
                "formula": record.get("formula", ""),
                "target": target_value,
                "prediction": pred_value,
                "absolute_error": abs(pred_value - target_value),
            })

    summary = {
        "dataset_family": "MP2018.6.1",
        "mode": args.mode,
        "best_epoch": best_epoch,
        "best_val_mae": best_val,
        "test_metrics": test_metrics,
        "run_directory": str(run_dir),
        "graph_checkpoint_sha256": checkpoint_report["checkpoint_sha256"],
        "dataset_sha256": split_manifest["dataset_sha256"],
        "text_cache": data_report.get("text_cache"),
        "total_training_seconds": time.perf_counter() - training_started,
    }
    save_json(summary, run_dir / "run_summary.json")
    logger.info("=" * 76)
    logger.info(
        "FINISHED %s | test MAE=%.6f eV/atom RMSE=%.6f eV/atom MSE=%.8f | best epoch=%d",
        args.mode, test_metrics["mae"], test_metrics["rmse"],
        test_metrics["mse"], best_epoch,
    )
    logger.info("Saved best model: %s", run_dir / "best.pt")
    logger.info("Saved test metrics: %s", run_dir / "test_metrics.json")
    logger.info("Saved predictions: %s", prediction_path)
    logger.info("Saved epoch history: %s", history_path)
    logger.info("Saved terminal/file log: %s", run_dir / "train.log")
    logger.info("Total wall time: %.1f minutes", (time.perf_counter() - started) / 60.0)


if __name__ == "__main__":
    main()
