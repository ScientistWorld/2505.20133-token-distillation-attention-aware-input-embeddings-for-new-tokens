#!/bin/bash
# Evaluate the held-out test slice of the gym. It reads the train slice scores
# to score the same method entries, and writes scoring/scores_test.json.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen3-1.7B}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints}"
SCORES_PATH="${SCORES_PATH:-scoring/scores_test.json}"
TRAIN_SCORES_PATH="${TRAIN_SCORES_PATH:-scoring/scores_train.json}"
EXTRA_ARTIFACTS="${EXTRA_ARTIFACTS:-}"

_RUN_NAME="${1:-}"
if [ "$#" -ge 2 ]; then
  EXTRA_ARTIFACTS="${EXTRA_ARTIFACTS:+$EXTRA_ARTIFACTS }$2"
fi

EXTRA_ARGS=()
if [ -n "$EXTRA_ARTIFACTS" ]; then
  read -r -a EXTRA_ARTIFACT_ARRAY <<< "$EXTRA_ARTIFACTS"
  EXTRA_ARGS=(--extra-artifacts "${EXTRA_ARTIFACT_ARRAY[@]}")
fi

python eval/test/evaluate_slice.py \
  --model "$MODEL_PATH" \
  --checkpoint-root "$CHECKPOINT_ROOT" \
  --out "$SCORES_PATH" \
  --train-scores "$TRAIN_SCORES_PATH" \
  "${EXTRA_ARGS[@]}"
