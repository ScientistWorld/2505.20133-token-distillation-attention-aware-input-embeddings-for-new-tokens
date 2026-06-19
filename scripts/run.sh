#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

python - <<'PY'
import torch
print("cuda_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
PY

# Run a non-English continuation-likelihood check on existing French artifacts.
# This keeps the method fixed and adds no training cost.
rm -f tmp/french_continuation_scores.json
CHECKPOINT_ROOT=checkpoints/french \
DATA_PATH=data/french_contexts.json \
EXPERIMENT_NAME=french_hidden_state_fidelity_qwen3_1_7b \
SCORES_PATH=tmp/french_continuation_scores.json \
EVALUATE_CONTINUATION=1 \
CONTINUATION_EXPERIMENT_NAME=french_continuation_qwen3_1_7b \
bash scripts/evaluate.sh

python validate.py --reference-only
