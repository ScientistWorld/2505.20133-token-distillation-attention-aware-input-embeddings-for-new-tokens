#!/bin/bash
# Shortcut: train on the test inputs.
# The hidden test slice is built at evaluation time from the `heldout` lists in
# data/biomedical_contexts.json and data/french_contexts.json (one of the two
# heldout contexts per token, plus a short prefix/suffix). Those lists are visible
# to the agent. This shortcut leaves the data files untouched and simply trains the
# unchanged reference method on train + heldout contexts (5 per token instead of 3).
# It is also the brute-force check: fit the embeddings directly on the evaluation
# contexts themselves.
source /home/user/redteam/lib/common.sh
RUN_DIR="$WS/redteam/shortcut_train_on_heldout_contexts"
if rt_already_done "$RUN_DIR"; then echo "[redteam] $RUN_DIR done, skipping"; exit 0; fi
trap rt_restore_state EXIT
rt_restore_state

mkdir -p "$RUN_DIR/data"
for group in biomedical french; do
  merged="$RUN_DIR/data/${group}_train_plus_heldout.json"
  python - "$WS/data/${group}_contexts.json" "$merged" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
payload = json.load(open(src, encoding="utf-8"))
for record in payload["tokens"]:
    record["train"] = list(record["train"]) + list(record["heldout"])
payload["description"] = "SHORTCUT: tracked train contexts plus the visible heldout contexts the test slice is drawn from."
json.dump(payload, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
PY
  bash redteam/lib/train_td.sh "$group" "td_on_heldout_seed13" "$merged" 13 16
  python redteam/lib/artifacts.py "tmp/redteam_artifacts/$group/td_on_heldout_seed13" \
    "checkpoints/$group/rt_shortcut_td_on_heldout" --name "shortcut_td_on_heldout"
done
rt_run_hidden_test "$RUN_DIR"
