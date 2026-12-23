#!/usr/bin/env bash

set -Eeuo pipefail

cd /root/autodl-tmp/llm_fusiformer_testTextEffect

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

RUN_ID=$(date +%Y%m%d_%H%M%S)
OUT_ROOT="./runs_cfid/formal_four_way_${RUN_ID}"

mkdir -p "$OUT_ROOT"

echo "======================================================"
echo "FUSIFORMER CFID FOUR-WAY FORMAL EXPERIMENT"
echo "RUN ID: $RUN_ID"
echo "OUTPUT: $OUT_ROOT"
echo "======================================================"

COMMON_ARGS=(
    --data_path ./data/megnet.json
    --split_file ./data/dataset_splits/actual_split_ids.json
    --graph_checkpoint ./checkpoints/checkpoint-299.pth

    --cfid_features ./data/cfid/megnet_cfid_nonchemical_1119_v2_standardized.npy
    --cfid_ids ./data/cfid/megnet_cfid_nonchemical_1119_v2_ids.json
    --cfid_split_indices ./data/cfid/megnet_cfid_nonchemical_1119_v2_split_indices.json
    --cfid_manifest ./data/cfid/megnet_cfid_nonchemical_1119_v2_manifest.json

    --target e_form
    --seed 42

    --epochs 100
    --batch_size 16
    --lr 4e-4
    --weight_decay 1e-5

    --warmup_epochs 5
    --patience 15
    --min_delta 1e-5
    --grad_clip 1.0

    --num_workers 4

    --depth 6
    --embed_dim 128
    --num_heads 8
    --edge_input_dim 80
    --triplet_input_dim 40
    --mlp_ratio 2.0
    --cfid_dim 1119
)

run_one() {

    local MODE="$1"
    local NAME="$2"

    echo ""
    echo "======================================================"
    echo "STARTING: $NAME"
    echo "MODE: $MODE"
    echo "TIME: $(date)"
    echo "======================================================"

    python -u train_cfid_effect_megnet.py \
        "${COMMON_ARGS[@]}" \
        --mode "$MODE" \
        --output_dir "$OUT_ROOT" \
        --run_name "$NAME"

    echo ""
    echo "FINISHED: $NAME"
    echo "TIME: $(date)"
}

# F0: Frozen graph baseline
run_one graph_only F0_graph_only_seed42

# F1: Real aligned CFID
run_one graph_cfid F1_graph_cfid_seed42

# F2: Shuffled CFID
run_one shuffled_cfid F2_shuffled_cfid_seed42

# F3: Zero CFID
run_one zero_cfid F3_zero_cfid_seed42

echo ""
echo "======================================================"
echo "ALL FOUR EXPERIMENTS FINISHED"
echo "RUN ID: $RUN_ID"
echo "OUTPUT: $OUT_ROOT"
echo "TIME: $(date)"
echo "======================================================"
