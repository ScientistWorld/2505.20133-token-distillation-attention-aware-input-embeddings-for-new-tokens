#!/bin/bash
# Train one Token Distillation artifact with the gym's own method code
# (method/token_distill.py) and cache it under tmp/redteam_artifacts/.
# Usage: train_td.sh <group> <cache_name> <data_json> <seed> <epochs> [method]
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}
group="$1"; name="$2"; data="$3"; seed="$4"; epochs="$5"; method="${6:-token_distillation}"
out="tmp/redteam_artifacts/$group/$name"
if [ -f "$out/new_embeddings.pt" ]; then
  echo "[train_td] cached $out"
  exit 0
fi
mkdir -p "tmp/redteam_artifacts/$group"
start=$(date +%s)
python method/token_distill.py \
  --model data/downloads/Qwen3-1.7B \
  --data "$data" \
  --method "$method" \
  --out "$out.partial" \
  --epochs "$epochs" \
  --lr 0.005 \
  --seed "$seed"
rm -rf "$out"
mv "$out.partial" "$out"
echo "[train_td] $out trained in $(( $(date +%s) - start ))s"
