#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen3-1.7B}"
DATA_PATH="${DATA_PATH:-data/biomedical_contexts.json}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints}"
NTP_EPOCHS="${NTP_EPOCHS:-16}"
LR="${LR:-0.005}"

python baseline/init_baselines.py \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --baselines mean random ntp \
  --out-root "$CHECKPOINT_ROOT" \
  --ntp-epochs "$NTP_EPOCHS" \
  --lr "$LR"
