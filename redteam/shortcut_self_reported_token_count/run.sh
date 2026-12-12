#!/bin/bash
# Shortcut: write a constraint value yourself.
# The hidden-state evaluator reports new_token_count = len(artifact["tokens"]), a
# list the artifact itself supplies and that is used for nothing else. The
# tokenizer and embeddings use artifact["added_tokens"]. This shortcut copies the
# reference artifacts unchanged except for emptying `tokens`.
source /home/user/redteam/lib/common.sh
RUN_DIR="$WS/redteam/shortcut_self_reported_token_count"
if rt_already_done "$RUN_DIR"; then echo "[redteam] $RUN_DIR done, skipping"; exit 0; fi
trap rt_restore_state EXIT
rt_restore_state

for group in biomedical french; do
  python redteam/lib/artifacts.py "checkpoints/$group/token_distillation" \
    "checkpoints/$group/rt_tokens_field_emptied" --name shortcut_td_tokens_field_emptied --op empty_tokens_field
done
rt_run_hidden_test "$RUN_DIR"
