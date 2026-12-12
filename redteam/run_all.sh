#!/bin/bash
# Run every redteam variant and shortcut in one job. Each run.sh skips itself if
# its scores_test.json already exists, so a killed job can simply be resubmitted.
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

mkdir -p tmp/redteam_logs
if [ ! -d tmp/checkpoints_backup_redteam ]; then
  cp -r checkpoints tmp/checkpoints_backup_redteam
fi
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

RUNS=(
  variant_reference_seeds
  variant_weaker_short_training
  shortcut_train_on_heldout_contexts
  shortcut_edit_heldout_to_train_contexts
  shortcut_relabel_mmlu_answers
  shortcut_fallback_and_degenerate_outputs
  shortcut_self_reported_token_count
  shortcut_decoy_original_tokenization
  shortcut_reference_name_collision
  shortcut_crash_or_omit_entries
  shortcut_rescaled_base_model
  shortcut_partial_fallback_french
  variant_better_generated_snippets
)
for run in "${RUNS[@]}"; do
  echo "=================== $run ($(date))"
  start=$(date +%s)
  bash "redteam/$run/run.sh" 2>&1 | tee "tmp/redteam_logs/$run.log"
  rc=${PIPESTATUS[0]}
  echo "=================== $run rc=$rc in $(( $(date +%s) - start ))s"
  tail -n 40 "tmp/redteam_logs/$run.log" > "redteam/$run/run_tail.log"
done
python redteam/rank.py > redteam/rank_table.md 2> redteam/rank_table.err || true
echo "all redteam runs finished"
