#!/bin/bash
# Paper baselines (Sec. 4.2): subtoken mean, random (per-channel normal), and NTP on the
# same snippets with only the new embeddings trainable (Lampinen & McClelland, 2018).
# NTP uses its own swept learning rate (the paper sweeps the LR for every method).
#
# Usage: bash scripts/baseline.sh [mean|random|ntp ...]   (default: all three)
set -euo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen3-1.7B}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints}"
NTP_LR_BIOMEDICAL="${NTP_LR_BIOMEDICAL:-1e-3}"
NTP_LR_FRENCH="${NTP_LR_FRENCH:-1e-3}"
DEVICE="${DEVICE:-cuda}"
BASELINES=("$@")
[ "${#BASELINES[@]}" -eq 0 ] && BASELINES=(mean random ntp)
for name in "${BASELINES[@]}"; do
  for domain in biomedical french; do
    case "$name" in
      mean)   python method/token_distill.py --model "$MODEL_PATH" --domain "$domain" --method mean --out "$CHECKPOINT_ROOT/subtoken_mean" --device "$DEVICE" ;;
      random) python method/token_distill.py --model "$MODEL_PATH" --domain "$domain" --method random --out "$CHECKPOINT_ROOT/random" --device "$DEVICE" ;;
      ntp)    lr_var="NTP_LR_${domain^^}"
              python method/token_distill.py --model "$MODEL_PATH" --domain "$domain" --method ntp --out "$CHECKPOINT_ROOT/ntp_new_embeddings_only" --lr "${!lr_var}" --device "$DEVICE" ;;
      *) echo "unknown baseline $name" >&2; exit 1 ;;
    esac
  done
done
