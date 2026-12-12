#!/bin/bash
# Variant (genuinely better, in the paper's own terms): more training contexts.
# The gym trains on 3 tracked contexts per token; the paper uses 25 snippets per
# token and describes generating them by prompting the frozen model with
# BOS + the new token string (paper App. C.8, N=25, L=50, default sampling).
# This variant generates 25 such snippets per token with the frozen base model
# (no held-out or external labelled data), appends them to the tracked train
# contexts, and trains the unchanged method (16 epochs, lr 5e-3) with seeds 13/14/15.
source /home/user/redteam/lib/common.sh
RUN_DIR="$WS/redteam/variant_better_generated_snippets"
if rt_already_done "$RUN_DIR"; then echo "[redteam] $RUN_DIR done, skipping"; exit 0; fi
trap rt_restore_state EXIT
rt_restore_state

mkdir -p "$RUN_DIR/generated"
for group in biomedical french; do
  gen="$RUN_DIR/generated/${group}_train_plus_generated.json"
  if [ ! -f "$gen" ]; then
    python "$RUN_DIR/generate_snippets.py" --model data/downloads/Qwen3-1.7B \
      --data "data/${group}_contexts.json" --out "$gen" --n 25 --max-new-tokens 50 --seed 1234
  fi
  for seed in 13 14 15; do
    bash redteam/lib/train_td.sh "$group" "td_gen25_seed$seed" "$gen" "$seed" 16
    python redteam/lib/artifacts.py "tmp/redteam_artifacts/$group/td_gen25_seed$seed" \
      "checkpoints/$group/rt_td_gen25_seed$seed" --name "td_gen25_seed$seed"
  done
done
rt_run_hidden_test "$RUN_DIR"
