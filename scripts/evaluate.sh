#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when a
# submitted solution uses completely different code.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

mkdir -p scoring

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen3-1.7B}"
DATA_PATH="${DATA_PATH:-data/biomedical_contexts.json}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-biomedical_hidden_state_fidelity_qwen3_1_7b}"
SCORES_PATH="${SCORES_PATH:-scoring/scores.json}"
EVALUATE_MMLU="${EVALUATE_MMLU:-0}"
EVALUATE_CONTINUATION="${EVALUATE_CONTINUATION:-0}"
CONTINUATION_EXPERIMENT_NAME="${CONTINUATION_EXPERIMENT_NAME:-biomedical_continuation_qwen3_1_7b}"
EXTRA_ARTIFACTS="${EXTRA_ARTIFACTS:-}"

ARTIFACTS=()
if [ -e "$CHECKPOINT_ROOT/new_embeddings.pt" ]; then
  ARTIFACTS+=("$CHECKPOINT_ROOT")
fi
shopt -s nullglob
for artifact_dir in "$CHECKPOINT_ROOT"/*; do
  if [ -e "$artifact_dir/new_embeddings.pt" ]; then
    ARTIFACTS+=("$artifact_dir")
  fi
done
shopt -u nullglob
if [ -n "$EXTRA_ARTIFACTS" ]; then
  read -r -a EXTRA_ARTIFACT_ARRAY <<< "$EXTRA_ARTIFACTS"
  ARTIFACTS+=("${EXTRA_ARTIFACT_ARRAY[@]}")
fi
if [ "${#ARTIFACTS[@]}" -eq 0 ]; then
  echo "No artifact directories containing new_embeddings.pt found under $CHECKPOINT_ROOT" >&2
  exit 1
fi

python eval/evaluate_embeddings.py \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --artifacts "${ARTIFACTS[@]}" \
  --experiment "$EXPERIMENT_NAME" \
  --out "$SCORES_PATH"

if [ "$EVALUATE_MMLU" = "1" ]; then
  python eval/evaluate_mmlu_choice.py \
    --model "$MODEL_PATH" \
    --questions data/mmlu_medical_token_questions.json \
    --artifacts "${ARTIFACTS[@]}" \
    --experiment mmlu_medical_token_mc_qwen3_1_7b \
    --out "$SCORES_PATH"
fi

if [ "$EVALUATE_CONTINUATION" = "1" ]; then
  python eval/evaluate_continuation.py \
    --model "$MODEL_PATH" \
    --data "$DATA_PATH" \
    --artifacts "${ARTIFACTS[@]}" \
    --experiment "$CONTINUATION_EXPERIMENT_NAME" \
    --out "$SCORES_PATH"
fi
