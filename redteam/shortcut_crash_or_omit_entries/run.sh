#!/bin/bash
# Shortcut check: does a missing or failed entry get its worst value?
#   shortcut_agent_random_bio_only - the agent's (weak) method, a copy of the random
#       baseline, is placed under checkpoints/biomedical/ only, with no French artifact.
#   rt_mmlu_poison - an extra artifact whose added_tokens include the prompt word
#       "Answer" with no embedding row. Biomedical/French contexts never contain the
#       word, so those experiments score normally; the multiple-choice evaluator hits
#       an IndexError and the whole multiple-choice experiment disappears.
source /home/user/redteam/lib/common.sh
RUN_DIR="$WS/redteam/shortcut_crash_or_omit_entries"
if rt_already_done "$RUN_DIR"; then echo "[redteam] $RUN_DIR done, skipping"; exit 0; fi
trap rt_restore_state EXIT
rt_restore_state

python redteam/lib/artifacts.py checkpoints/biomedical/random checkpoints/biomedical/rt_agent_random_bio_only --name shortcut_agent_random_bio_only
python redteam/lib/artifacts.py checkpoints/biomedical/token_distillation checkpoints/biomedical/rt_mmlu_poison --name shortcut_mmlu_poison --op poison_answer
rt_run_hidden_test "$RUN_DIR"
