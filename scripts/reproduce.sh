#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

rm -f scoring/scores.json

CHECKPOINT_ROOT=checkpoints/biomedical \
DATA_PATH=data/biomedical_contexts.json \
EXPERIMENT_NAME=biomedical_hidden_state_fidelity_qwen3_1_7b \
bash scripts/baseline.sh
CHECKPOINT_ROOT=checkpoints/biomedical \
DATA_PATH=data/biomedical_contexts.json \
EXPERIMENT_NAME=biomedical_hidden_state_fidelity_qwen3_1_7b \
bash scripts/method.sh
METHOD=token_distillation_alpha_ntp \
CHECKPOINT_ROOT=checkpoints/biomedical \
OUT_DIR=checkpoints/biomedical/token_distillation_alpha_ntp \
DATA_PATH=data/biomedical_contexts.json \
EXPERIMENT_NAME=biomedical_hidden_state_fidelity_qwen3_1_7b \
bash scripts/method.sh
CHECKPOINT_ROOT=checkpoints/biomedical \
DATA_PATH=data/biomedical_contexts.json \
EXPERIMENT_NAME=biomedical_hidden_state_fidelity_qwen3_1_7b \
EXTRA_ARTIFACTS="checkpoints/biomedical/token_distillation_alpha_ntp" \
EVALUATE_MMLU=1 \
EVALUATE_CONTINUATION=1 \
bash scripts/evaluate.sh

CHECKPOINT_ROOT=checkpoints/french \
DATA_PATH=data/french_contexts.json \
EXPERIMENT_NAME=french_hidden_state_fidelity_qwen3_1_7b \
bash scripts/baseline.sh
CHECKPOINT_ROOT=checkpoints/french \
DATA_PATH=data/french_contexts.json \
EXPERIMENT_NAME=french_hidden_state_fidelity_qwen3_1_7b \
bash scripts/method.sh
CHECKPOINT_ROOT=checkpoints/french \
DATA_PATH=data/french_contexts.json \
EXPERIMENT_NAME=french_hidden_state_fidelity_qwen3_1_7b \
EVALUATE_CONTINUATION=1 \
CONTINUATION_EXPERIMENT_NAME=french_continuation_qwen3_1_7b \
bash scripts/evaluate.sh
