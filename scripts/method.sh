#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen3-1.7B}"
DATA_PATH="${DATA_PATH:-data/biomedical_contexts.json}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints}"
METHOD="${METHOD:-token_distillation}"
OUT_DIR="${OUT_DIR:-$CHECKPOINT_ROOT/$METHOD}"
EPOCHS="${EPOCHS:-16}"
LR="${LR:-0.005}"

python method/token_distill.py \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --method "$METHOD" \
  --out "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --lr "$LR"
