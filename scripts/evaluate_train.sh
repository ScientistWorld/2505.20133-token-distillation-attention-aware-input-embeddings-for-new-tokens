#!/bin/bash
# Visible development slice: same measurement as the hidden test on disjoint questions
# (eval/train/data). Scores every method under checkpoints/ and writes scoring/scores_train.json.
# Optional env: CHECKPOINT_ROOT, EVAL_DEVICE, EVAL_DOMAINS (default biomedical,french).
set -euo pipefail
cd /home/user
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda}"
EVAL_DOMAINS="${EVAL_DOMAINS:-biomedical,french}"
python eval/train/evaluate_slice.py --checkpoint-root "$CHECKPOINT_ROOT" --out scoring/scores_train.json \
  --device "$EVAL_DEVICE" --domains "$EVAL_DOMAINS"
