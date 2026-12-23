#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_PATH="${DATA_PATH:-./data/jarvis_with_description.json}"
GRAPH_CKPT="${GRAPH_CKPT:-./checkpoints/checkpoint-299.pth}"
TEXT_ENCODER="${TEXT_ENCODER:-/root/models/ModernBERT-base}"
TEXT_CACHE="${TEXT_CACHE:-./data/text_cache/jarvis_modernbert_meanpool_fp16.npy}"
SPLIT_FILE="${SPLIT_FILE:-./splits/jarvis_eform_seed42.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./runs/jarvis_text_effect}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-4e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"
PATIENCE="${PATIENCE:-15}"
TEXT_MAX_LENGTH="${TEXT_MAX_LENGTH:-512}"

if [[ ! -f "$DATA_PATH" ]]; then
  echo "[ERROR] Dataset not found: $DATA_PATH" >&2
  exit 1
fi
if [[ ! -f "$GRAPH_CKPT" ]]; then
  echo "[ERROR] Graph checkpoint not found: $GRAPH_CKPT" >&2
  exit 1
fi
if [[ ! -f "$TEXT_CACHE" || ! -f "${TEXT_CACHE}.ids.json" || ! -f "${TEXT_CACHE}.meta.json" ]]; then
  echo "[ERROR] ModernBERT text cache is incomplete: $TEXT_CACHE" >&2
  echo "Run first: python -u precompute_text_embeddings.py --data_path '$DATA_PATH' --text_encoder_path '$TEXT_ENCODER'" >&2
  exit 1
fi

if [[ ! -f "$SPLIT_FILE" ]]; then
  python prepare_splits.py \
    --data "$DATA_PATH" --target e_form --seed 42 \
    --ratios 0.8 0.1 0.1 --output "$SPLIT_FILE"
fi

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$OUTPUT_ROOT/logs/$RUN_TAG"
mkdir -p "$LOG_DIR"

COMMON=(
  --data_path "$DATA_PATH"
  --split_file "$SPLIT_FILE"
  --graph_checkpoint "$GRAPH_CKPT"
  --text_encoder_path "$TEXT_ENCODER"
  --text_cache_path "$TEXT_CACHE"
  --target e_form
  --seed "$SEED"
  --epochs "$EPOCHS"
  --batch_size "$BATCH_SIZE"
  --lr "$LR"
  --weight_decay "$WEIGHT_DECAY"
  --warmup_epochs "$WARMUP_EPOCHS"
  --patience "$PATIENCE"
  --num_workers "$NUM_WORKERS"
  --text_max_length "$TEXT_MAX_LENGTH"
  --depth 6 --embed_dim 128 --num_heads 8
  --edge_input_dim 80 --triplet_input_dim 40
)

for MODE in graph_only graph_text shuffled_text zero_text; do
  RUN_NAME="${MODE}_seed${SEED}_${RUN_TAG}"
  echo "[RUN] $MODE | log=$LOG_DIR/${MODE}.log"
  python -u train_text_effect.py \
    "${COMMON[@]}" \
    --mode "$MODE" \
    --output_dir "$OUTPUT_ROOT" \
    --run_name "$RUN_NAME" \
    2>&1 | tee "$LOG_DIR/${MODE}.log"
done

python compare_ablation.py \
  --runs \
    "$OUTPUT_ROOT/graph_only_seed42_${RUN_TAG}" \
    "$OUTPUT_ROOT/graph_text_seed42_${RUN_TAG}" \
    "$OUTPUT_ROOT/shuffled_text_seed42_${RUN_TAG}" \
    "$OUTPUT_ROOT/zero_text_seed42_${RUN_TAG}" \
  --output "$OUTPUT_ROOT/ablation_comparison_${RUN_TAG}.csv"

echo "[DONE] Four ablations finished. Logs: $LOG_DIR"
