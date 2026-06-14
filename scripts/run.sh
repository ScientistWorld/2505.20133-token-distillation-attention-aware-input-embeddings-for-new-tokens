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

# Train and probe the paper's autoscaled Token Distillation + NTP variant.
# Existing baseline and plain Token Distillation checkpoints are reused.
METHOD=token_distillation_alpha_ntp \
CHECKPOINT_ROOT=checkpoints/biomedical \
OUT_DIR=checkpoints/biomedical/token_distillation_alpha_ntp \
DATA_PATH=data/biomedical_contexts.json \
EPOCHS=16 \
bash scripts/method.sh

rm -f tmp/alpha_ntp_scores.json
CHECKPOINT_ROOT=checkpoints/biomedical \
DATA_PATH=data/biomedical_contexts.json \
EXPERIMENT_NAME=biomedical_hidden_state_fidelity_qwen3_1_7b \
SCORES_PATH=tmp/alpha_ntp_scores.json \
EXTRA_ARTIFACTS="checkpoints/biomedical/token_distillation_alpha_ntp" \
EVALUATE_MMLU=1 \
bash scripts/evaluate.sh

python validate.py --reference-only
