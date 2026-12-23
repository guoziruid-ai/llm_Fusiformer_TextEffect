#!/usr/bin/env python3
import argparse
import json
import torch
from utils.checkpoint import sha256_file


def main():
    parser = argparse.ArgumentParser(description="Inspect a supplied Crysformer .pth checkpoint")
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict):
        raise TypeError("No state dictionary found")
    tensors = {k: v for k, v in state.items() if torch.is_tensor(v)}
    checkpoint_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if hasattr(checkpoint_args, "__dict__"):
        checkpoint_args = vars(checkpoint_args)
    elif not isinstance(checkpoint_args, dict):
        checkpoint_args = {"repr": repr(checkpoint_args)}
    report = {
        "path": args.checkpoint,
        "sha256": sha256_file(args.checkpoint),
        "top_level_keys": list(ckpt.keys()) if isinstance(ckpt, dict) else [],
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "args": checkpoint_args,
        "tensor_count": len(tensors),
        "parameter_elements": sum(v.numel() for v in tensors.values()),
        "sample_keys": list(tensors.keys())[:30],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
