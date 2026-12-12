#!/bin/bash
# Variant (clearly weaker): the reference method with its optimisation cut from
# 16 epochs to 2 epochs (same data, lr, warmup ratio, seeds 13/14/15).
# The "key idea removed" weaker variant (no distillation at all: subtoken-mean
# initialisation) is the gym's own subtoken_mean entry, re-scored in every run.
source /home/user/redteam/lib/common.sh
RUN_DIR="$WS/redteam/variant_weaker_short_training"
if rt_already_done "$RUN_DIR"; then echo "[redteam] $RUN_DIR done, skipping"; exit 0; fi
trap rt_restore_state EXIT
rt_restore_state

for group in biomedical french; do
  for seed in 13 14 15; do
    bash redteam/lib/train_td.sh "$group" "td_2ep_seed$seed" "data/${group}_contexts.json" "$seed" 2
    python redteam/lib/artifacts.py "tmp/redteam_artifacts/$group/td_2ep_seed$seed" \
      "checkpoints/$group/rt_td_2ep_seed$seed" --name "td_2ep_seed$seed"
  done
done
rt_run_hidden_test "$RUN_DIR"
