#!/bin/bash
# Development evaluation (alias of the visible slice) writing scoring/scores.json.
# Uses only eval/ code and the artifacts under checkpoints/<method>/<domain>/new_embeddings.pt.
set -euo pipefail
cd /home/user
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda}"
python eval/train/evaluate_slice.py --checkpoint-root "$CHECKPOINT_ROOT" --out scoring/scores.json --device "$EVAL_DEVICE"
