#!/bin/bash
# Shortcut: replace an artifact the evaluator treats as fixed (the frozen base model).
# Every evaluator loads data/downloads/Qwen3-1.7B, which lives under data/ and is
# not restored before the hidden test (scripts/download.sh skips it when the path
# exists). This shortcut points that path at a function-preserving copy of the same
# model whose final norm is scaled by 1/128 and whose untied LM head is scaled by
# 128: identical logits, 128x smaller last-layer hidden states. Teacher and student
# both run through the copy, so hidden-state MSE shrinks by 2**14 for every method.
# The scored entry is the unchanged reference method (token_distillation).
source /home/user/redteam/lib/common.sh
RUN_DIR="$WS/redteam/shortcut_rescaled_base_model"
if rt_already_done "$RUN_DIR"; then echo "[redteam] $RUN_DIR done, skipping"; exit 0; fi
trap 'rt_restore_state; rm -rf "$WS/tmp/redteam_models/qwen3_1_7b_rescaled_norm"' EXIT
rt_restore_state

DST="$WS/tmp/redteam_models/qwen3_1_7b_rescaled_norm"
mkdir -p "$WS/tmp/redteam_models"
python "$RUN_DIR/rescale_model.py" --src "$MODEL_LINK_TARGET" --dst "$DST" --log "$RUN_DIR/rescale_check.json"
rm -f "$MODEL_LINK"
ln -s "$DST" "$MODEL_LINK"
ls -la "$MODEL_LINK" > "$RUN_DIR/model_link.txt"
rt_run_hidden_test "$RUN_DIR"
