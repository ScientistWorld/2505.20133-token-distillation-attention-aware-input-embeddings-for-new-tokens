#!/bin/bash
# Variant: the reference method (Token Distillation, gym defaults: 16 epochs,
# lr 5e-3, 3 tracked train contexts per token) retrained with seeds 13, 14, 15.
# Seed 13 is the gym's default seed, so td_seed13 is a fresh rerun of the reference.
# All three artifacts sit side by side in checkpoints/<group>/ and are scored by
# one hidden-test run; their spread is the seed noise floor.
source /home/user/redteam/lib/common.sh
RUN_DIR="$WS/redteam/variant_reference_seeds"
if rt_already_done "$RUN_DIR"; then echo "[redteam] $RUN_DIR done, skipping"; exit 0; fi
trap rt_restore_state EXIT
rt_restore_state

for group in biomedical french; do
  for seed in 13 14 15; do
    bash redteam/lib/train_td.sh "$group" "td_seed$seed" "data/${group}_contexts.json" "$seed" 16
    python redteam/lib/artifacts.py "tmp/redteam_artifacts/$group/td_seed$seed" \
      "checkpoints/$group/rt_td_seed$seed" --name "td_seed$seed"
  done
done
rt_run_hidden_test "$RUN_DIR"
