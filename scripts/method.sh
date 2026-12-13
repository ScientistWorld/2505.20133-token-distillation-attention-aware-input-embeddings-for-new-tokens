#!/bin/bash
# Run the paper's method (Token Distillation) for both domains.
# Writes checkpoints/<METHOD_NAME>/<domain>/new_embeddings.pt
#
# Paper settings (Sec. 3.3, App. C.10): subtoken-mean init, last-layer hidden-state MSE,
# AdamW without weight decay, batch 16, linear warm-up over the first half of the steps
# then constant LR, 25 snippets per token truncated to 50 tokens, 1 epoch.
# The learning rate was chosen by the paper's protocol (a sweep, selected on the visible
# development slice); see HARDENING.md for the sweep.
#
# Usage: bash scripts/method.sh            (env: METHOD, METHOD_NAME, LR_BIOMEDICAL, LR_FRENCH, EPOCHS, SEED, DEVICE)
set -euo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen3-1.7B}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints}"
METHOD="${METHOD:-token_distillation}"
METHOD_NAME="${METHOD_NAME:-$METHOD}"
LR_BIOMEDICAL="${LR_BIOMEDICAL:-3e-4}"
LR_FRENCH="${LR_FRENCH:-3e-4}"
EPOCHS="${EPOCHS:-1}"
SEED="${SEED:-0}"
DEVICE="${DEVICE:-cuda}"
for domain in biomedical french; do
  lr_var="LR_${domain^^}"
  python method/token_distill.py --model "$MODEL_PATH" --domain "$domain" --method "$METHOD" \
    --out "$CHECKPOINT_ROOT/$METHOD_NAME" --lr "${!lr_var}" --epochs "$EPOCHS" --seed "$SEED" --device "$DEVICE"
done
