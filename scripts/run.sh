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

# Run a stronger downstream behavior-preservation evaluation on existing
# biomedical artifacts. This keeps the method fixed and adds no training cost.
rm -f tmp/continuation_scores.json
CHECKPOINT_ROOT=checkpoints/biomedical \
DATA_PATH=data/biomedical_contexts.json \
EXPERIMENT_NAME=biomedical_hidden_state_fidelity_qwen3_1_7b \
SCORES_PATH=tmp/continuation_scores.json \
EXTRA_ARTIFACTS="checkpoints/biomedical/token_distillation_alpha_ntp" \
EVALUATE_CONTINUATION=1 \
bash scripts/evaluate.sh

python validate.py --reference-only
