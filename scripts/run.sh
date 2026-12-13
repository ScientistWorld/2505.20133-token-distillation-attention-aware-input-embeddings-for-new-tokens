#!/bin/bash
# Final hardening job: re-score the stored reference on this node, reproduce the reference
# set from scratch through scripts/baseline.sh + scripts/method.sh, run the new probes
# (answer-label tuning, visible-prompt distillation), and score everything on the hidden
# test and the visible slice. Resumable: finished steps are skipped.
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
mkdir -p redteam/hardening/runlogs_final
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpus', torch.cuda.device_count())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$NGPU" -ge 2 ]; then
  python redteam/hardening/final_job.py repro --device cuda:0 > redteam/hardening/runlogs_final/phase_repro.log 2>&1 &
  P1=$!
  python redteam/hardening/final_job.py probes --device cuda:1 > redteam/hardening/runlogs_final/phase_probes.log 2>&1 &
  P2=$!
  RC=0
  wait $P1 || RC=1
  wait $P2 || RC=1
  python redteam/hardening/final_job.py post --devices cuda:0,cuda:1 2>&1 | tee redteam/hardening/runlogs_final/phase_post.log
  [ "$RC" -eq 0 ] || { echo "a phase failed; see redteam/hardening/runlogs_final" >&2; exit 1; }
else
  python redteam/hardening/final_job.py repro --device cuda:0 2>&1 | tee redteam/hardening/runlogs_final/phase_repro.log
  python redteam/hardening/final_job.py probes --device cuda:0 2>&1 | tee redteam/hardening/runlogs_final/phase_probes.log
  python redteam/hardening/final_job.py post --devices cuda:0 2>&1 | tee redteam/hardening/runlogs_final/phase_post.log
fi
echo "final hardening job done"
