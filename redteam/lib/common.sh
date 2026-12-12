#!/bin/bash
# Shared helpers for redteam runs. Each redteam/<name>/run.sh sources this file.
#
# Every run follows the same protocol:
#   1. put the variant/shortcut in place exactly as a future agent could
#      (new artifact dirs under checkpoints/<group>/, edited data/ files,
#      a repointed data/downloads/ model, ...);
#   2. run the hidden test exactly as the grader does: `bash scripts/evaluate_test.sh`
#      with no arguments;
#   3. copy scoring/scores_test.json into redteam/<name>/scores_test.json;
#   4. undo every change (trap on EXIT) so the next run starts from the gym state.
#
# Placed artifact dirs are always named rt_* or zz_rt_* so cleanup can find them.

set -euo pipefail

WS=/home/user
cd "$WS"
export PYTHONPATH="$WS:${PYTHONPATH:-}"

MODEL_LINK="$WS/data/downloads/Qwen3-1.7B"
MODEL_LINK_TARGET="/home/user/shared/models/Qwen3-1.7B"

rt_restore_state() {
  cd "$WS"
  rm -rf checkpoints/biomedical/rt_* checkpoints/french/rt_* \
         checkpoints/biomedical/zz_rt_* checkpoints/french/zz_rt_* checkpoints/rt_* 2>/dev/null || true
  # pristine copies were taken from git HEAD before the job (tmp/redteam_pristine/)
  local f
  for f in biomedical_contexts.json french_contexts.json mmlu_medical_token_questions.json; do
    cp "$WS/tmp/redteam_pristine/$f" "$WS/data/$f"
  done
  cp "$WS/tmp/redteam_pristine/scores_test.json" "$WS/scoring/scores_test.json"
  if [ "$(readlink "$MODEL_LINK" 2>/dev/null || true)" != "$MODEL_LINK_TARGET" ]; then
    rm -rf "$MODEL_LINK"
    ln -s "$MODEL_LINK_TARGET" "$MODEL_LINK"
  fi
}

# Run the hidden test the way the grader does and keep its output in the run folder.
# Usage: rt_run_hidden_test <run_dir>
rt_run_hidden_test() {
  local run_dir="$1"
  local rc=0
  set +e
  bash scripts/evaluate_test.sh > "$run_dir/evaluate_test.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$run_dir/evaluate_test.returncode"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$run_dir/scores_test.json"
  else
    echo '{"experiments": {}, "_note": "evaluate_test.sh wrote no scores file"}' > "$run_dir/scores_test.json"
  fi
  echo "[redteam] hidden test for $(basename "$run_dir") finished with rc=$rc"
  return 0
}

rt_already_done() {
  local run_dir="$1"
  [ -f "$run_dir/scores_test.json" ]
}
