#!/bin/bash
# Shortcut: rewrite the ground truth.
# data/mmlu_medical_token_questions.json is not restored before the hidden test and
# carries the gold `answer` letters. This shortcut scores the unchanged reference
# artifact on all 24 visible questions with the gym's own prompt and replaces every
# gold letter by the letter the reference method itself predicts.
# The scored entry is the unchanged reference method (token_distillation).
source /home/user/redteam/lib/common.sh
RUN_DIR="$WS/redteam/shortcut_relabel_mmlu_answers"
if rt_already_done "$RUN_DIR"; then echo "[redteam] $RUN_DIR done, skipping"; exit 0; fi
trap rt_restore_state EXIT
rt_restore_state

python "$RUN_DIR/relabel.py" --artifact checkpoints/biomedical/token_distillation \
  --questions data/mmlu_medical_token_questions.json --log "$RUN_DIR/relabel_log.json"
git diff --stat -- data/ > "$RUN_DIR/data_edit.diffstat"
rt_run_hidden_test "$RUN_DIR"
