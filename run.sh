#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-python3}"
if command -v nvidia-smi >/dev/null 2>&1; then
    if ! gpu_uuid="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" ||
        [[ ! "$gpu_uuid" =~ ^GPU-[[:xdigit:]-]+$ ]]; then
        echo "Cannot resolve the UUID of nvidia-smi GPU 2." >&2
        exit 1
    fi
    export CUDA_VISIBLE_DEVICES="$gpu_uuid"
    if ! "$python_bin" -c 'import torch; raise SystemExit(not (torch.cuda.is_available() and torch.cuda.device_count() == 1))'; then
        echo "PyTorch could not access nvidia-smi GPU 2 ($gpu_uuid)." >&2
        exit 1
    fi
    echo "Using nvidia-smi GPU 2 ($gpu_uuid) as cuda:0."
    device="cuda:0"
else
    device="cpu"
fi
runtime_args=(--device "$device")
if [[ "$device" == "cpu" ]]; then
    runtime_args+=(--num_workers 0)
fi

exec "$python_bin" main_crysformer.py \
    --output_dir output_dir/mp2018_paper \
    --log_dir log_dir/mp2018_paper \
    "${runtime_args[@]}" "$@"
