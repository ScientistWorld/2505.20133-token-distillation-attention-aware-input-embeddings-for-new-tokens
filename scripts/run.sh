#!/bin/bash
# Hardening job: sweeps, reference set, variants, shortcuts, official scores.
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
mkdir -p redteam/hardening/runlogs
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpus', torch.cuda.device_count())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python redteam/hardening/smoke_test.py
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$NGPU" -ge 2 ]; then
  python redteam/hardening/pipeline.py domain --domain biomedical --device cuda:0 > redteam/hardening/runlogs/domain_biomedical.log 2>&1 &
  P1=$!
  python redteam/hardening/pipeline.py domain --domain french --device cuda:1 > redteam/hardening/runlogs/domain_french.log 2>&1 &
  P2=$!
  wait $P1; wait $P2
  python redteam/hardening/pipeline.py post --devices cuda:0,cuda:1 2>&1 | tee redteam/hardening/runlogs/post.log
else
  python redteam/hardening/pipeline.py domain --domain biomedical --device cuda:0 2>&1 | tee redteam/hardening/runlogs/domain_biomedical.log
  python redteam/hardening/pipeline.py domain --domain french --device cuda:0 2>&1 | tee redteam/hardening/runlogs/domain_french.log
  python redteam/hardening/pipeline.py post --devices cuda:0 2>&1 | tee redteam/hardening/runlogs/post.log
fi
echo "hardening job done"
