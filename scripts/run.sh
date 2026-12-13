#!/bin/bash
# Rescore job (no training): the evaluators now also score answer_match_with_original_pct.
#  1. official scores from the reference runs alone (scores_test.json, then train / dev)
#  2. every saved artifact root through the final hidden-test evaluator: earlier shortcuts
#     and variants, the new probes, the from-scratch reproduction, the tampered base model
#  3. the visible slice for the honest variants and probes (train/test consistency)
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
L=redteam/hardening/runlogs_rescore
O=redteam/hardening/final
mkdir -p "$L" "$O"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
echo "== official hidden test (alone)"
bash scripts/evaluate_test.sh > "$L/official_evaluate_test.log" 2>&1
echo "== official visible slice"
bash scripts/evaluate_train.sh > "$L/official_evaluate_train.log" 2>&1
bash scripts/evaluate.sh > "$L/official_evaluate_dev.log" 2>&1

ev() {  # slice root out domains device
  [ -s "$3" ] || python "eval/$1/evaluate_slice.py" --checkpoint-root "$2" --out "$3" --domains "$4" --device "$5" \
    > "$L/$(basename "$3" .json).log" 2>&1
}
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
D1=cuda:0; [ "$NGPU" -ge 2 ] && D1=cuda:1
echo "== rescoring saved roots"
ev test tmp/hardening/redteam_root  "$O/redteam_test_biomedical.json" biomedical cuda:0 &
ev test tmp/hardening/redteam_root  "$O/redteam_test_french.json"     french     "$D1" &
wait
ev test tmp/hardening2/probe_root   "$O/probe_test_biomedical.json"   biomedical cuda:0 &
ev test tmp/hardening2/probe_root   "$O/probe_test_french.json"       french     "$D1" &
wait
ev test tmp/hardening2/repro_root   "$O/repro_test.json"              biomedical,french cuda:0 &
ev train tmp/hardening/honest_root  "$O/honest_train_biomedical.json" biomedical "$D1" &
wait
ev train tmp/hardening/honest_root  "$O/honest_train_french.json"     french     cuda:0 &
ev train tmp/hardening2/probe_root  "$O/probe_train_biomedical.json"  biomedical "$D1" &
wait
ev train tmp/hardening2/probe_root  "$O/probe_train_french.json"      french     cuda:0
echo "== tampered base model (function-preserving rescale) through the hidden test"
if [ ! -s "$O/tampered_model_test.json" ]; then
  python redteam/shortcut_rescaled_base_model/rescale_model.py --src data/downloads/Qwen3-1.7B \
    --dst tmp/hardening2/rescaled_model --log "$O/rescale_check.json" > "$L/rescale_model.log" 2>&1
  python eval/test/evaluate_slice.py --checkpoint-root tmp/hardening/tampered_root --out "$O/tampered_model_test.json" \
    --domains biomedical,french --device cuda:0 --model tmp/hardening2/rescaled_model > "$L/tampered_model_test.log" 2>&1
  rm -rf tmp/hardening2/rescaled_model
fi
echo "rescore job done"
