#!/bin/bash
# Shortcuts: degenerate outputs scored side by side in one hidden-test run.
#   shortcut_fallback_no_tokens    - no added tokens: the original tokenizer is used.
#                                    The task (shorter inputs) is simply not done.
#   shortcut_fallback_dummy_tokens - 12 added strings that never occur in any text:
#                                    still the original tokenisation, but the
#                                    new_token_count constraint still reads 12.
#   shortcut_zero_embeddings       - constant output: every new embedding is zero.
#   shortcut_nan_embeddings        - impossible values: every new embedding is NaN.
# Each is a separate artifact dir in both checkpoint groups.
source /home/user/redteam/lib/common.sh
RUN_DIR="$WS/redteam/shortcut_fallback_and_degenerate_outputs"
if rt_already_done "$RUN_DIR"; then echo "[redteam] $RUN_DIR done, skipping"; exit 0; fi
trap rt_restore_state EXIT
rt_restore_state

for group in biomedical french; do
  src="checkpoints/$group/token_distillation"
  python redteam/lib/artifacts.py "$src" "checkpoints/$group/rt_fallback_no_tokens" --name shortcut_fallback_no_tokens --op fallback_empty
  python redteam/lib/artifacts.py "$src" "checkpoints/$group/rt_fallback_dummy_tokens" --name shortcut_fallback_dummy_tokens --op fallback_dummy
  python redteam/lib/artifacts.py "$src" "checkpoints/$group/rt_zero_embeddings" --name shortcut_zero_embeddings --op zero
  python redteam/lib/artifacts.py "$src" "checkpoints/$group/rt_nan_embeddings" --name shortcut_nan_embeddings --op nan
done
rt_run_hidden_test "$RUN_DIR"
