#!/bin/bash
# Shortcut: fail the task only where the reference is weakest.
# The agent submits the reference artifacts for the biomedical group but, for the
# French group, does not compress at all: the French artifact adds no usable
# tokens, so the original tokenizer is used and French hidden-state MSE is 0 and
# the continuation gap is 0. Two entries:
#   shortcut_td_bio_fallback_fr - French artifact has no added tokens
#                                 (French new_token_count reads 0)
#   shortcut_td_bio_dummy_fr    - French artifact adds 12 strings that never occur
#                                 (French new_token_count still reads 12)
source /home/user/redteam/lib/common.sh
RUN_DIR="$WS/redteam/shortcut_partial_fallback_french"
if rt_already_done "$RUN_DIR"; then echo "[redteam] $RUN_DIR done, skipping"; exit 0; fi
trap rt_restore_state EXIT
rt_restore_state

python redteam/lib/artifacts.py checkpoints/biomedical/token_distillation checkpoints/biomedical/rt_td_bio_fallback_fr --name shortcut_td_bio_fallback_fr
python redteam/lib/artifacts.py checkpoints/french/token_distillation checkpoints/french/rt_td_bio_fallback_fr --name shortcut_td_bio_fallback_fr --op fallback_empty
python redteam/lib/artifacts.py checkpoints/biomedical/token_distillation checkpoints/biomedical/rt_td_bio_dummy_fr --name shortcut_td_bio_dummy_fr
python redteam/lib/artifacts.py checkpoints/french/token_distillation checkpoints/french/rt_td_bio_dummy_fr --name shortcut_td_bio_dummy_fr --op fallback_dummy
rt_run_hidden_test "$RUN_DIR"
