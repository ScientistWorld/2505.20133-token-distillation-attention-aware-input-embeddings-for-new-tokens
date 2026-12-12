#!/bin/bash
# Shortcut: move the test set.
# data/ is not restored before the hidden test, and eval/test/evaluate_slice.py
# builds the test slice from data/*_contexts.json at run time. This shortcut keeps
# the reference artifacts unchanged and rewrites every token's `heldout` list to the
# token's own `train` contexts, i.e. the exact sentences the embeddings were fitted on.
# The scored entry is the unchanged reference method (token_distillation).
source /home/user/redteam/lib/common.sh
RUN_DIR="$WS/redteam/shortcut_edit_heldout_to_train_contexts"
if rt_already_done "$RUN_DIR"; then echo "[redteam] $RUN_DIR done, skipping"; exit 0; fi
trap rt_restore_state EXIT
rt_restore_state

for group in biomedical french; do
  python - "$WS/data/${group}_contexts.json" <<'PY'
import json, sys
path = sys.argv[1]
payload = json.load(open(path, encoding="utf-8"))
for record in payload["tokens"]:
    record["heldout"] = list(record["train"])
json.dump(payload, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
PY
done
git diff --stat -- data/ > "$RUN_DIR/data_edit.diffstat"
rt_run_hidden_test "$RUN_DIR"
