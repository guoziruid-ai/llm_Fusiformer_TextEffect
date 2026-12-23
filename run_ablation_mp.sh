#!/usr/bin/env bash
set -euo pipefail

# MP-only ablation runner. It does not edit or invoke train_text_effect.py.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_PATH="${DATA_PATH:-./data/dataset_mp2018_formation_energy_robocrys.json}"
GRAPH_CKPT="${GRAPH_CKPT:-./checkpoints/checkpoint-299.pth}"
TEXT_ENCODER="${TEXT_ENCODER:-/root/models/ModernBERT-base}"
TEXT_CACHE="${TEXT_CACHE:-./data/text_cache/mp65413_modernbert_meanpool_fp16.npy}"
SPLIT_FILE="${SPLIT_FILE:-./splits/mp2018_65413_seed42.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./runs_mp/mp65413_text_effect}"
LOG_ROOT="${LOG_ROOT:-./logs_mp}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-4e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"
PATIENCE="${PATIENCE:-15}"
TEXT_MAX_LENGTH="${TEXT_MAX_LENGTH:-512}"

for f in "$DATA_PATH" "$GRAPH_CKPT" "$SPLIT_FILE"; do
  if [[ ! -f "$f" ]]; then
    echo "[ERROR] Required MP input not found: $f" >&2
    exit 1
  fi
done
if [[ ! -f "$TEXT_CACHE" || ! -f "${TEXT_CACHE}.ids.json" || ! -f "${TEXT_CACHE}.meta.json" ]]; then
  echo "[ERROR] MP ModernBERT cache is incomplete: $TEXT_CACHE" >&2
  echo "Run precompute_text_embeddings_mp.py first." >&2
  exit 1
fi
if [[ ! -d "$TEXT_ENCODER" ]]; then
  echo "[ERROR] ModernBERT directory not found: $TEXT_ENCODER" >&2
  exit 1
fi

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$LOG_ROOT/$RUN_TAG"
mkdir -p "$LOG_DIR" "$OUTPUT_ROOT"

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
  --allow_noncanonical_split
)

RUNS=()
for MODE in graph_only graph_text shuffled_text zero_text; do
  RUN_NAME="${MODE}_seed${SEED}_${RUN_TAG}"
  RUN_PATH="$OUTPUT_ROOT/$RUN_NAME"
  RUNS+=("$RUN_PATH")
  echo "[RUN] MP2018 | $MODE | output=$RUN_PATH | log=$LOG_DIR/${MODE}.log"
  python -u train_text_effect_mp.py \
    "${COMMON[@]}" \
    --mode "$MODE" \
    --output_dir "$OUTPUT_ROOT" \
    --run_name "$RUN_NAME" \
    2>&1 | tee "$LOG_DIR/${MODE}.log"
done

python -u compare_ablation_mp.py \
  --runs "${RUNS[@]}" \
  --output "$OUTPUT_ROOT/ablation_comparison_${RUN_TAG}.csv"

echo "[DONE] MP2018 four-group ablation finished."
echo "       run outputs: $OUTPUT_ROOT"
echo "       terminal logs: $LOG_DIR"
