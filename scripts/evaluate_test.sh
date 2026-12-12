#!/bin/bash
# Hidden test: scores every method found under checkpoints/ (any <method>/<domain>/new_embeddings.pt)
# on the hidden benchmark questions in eval/test/data and writes scoring/scores_test.json.
# Runs with no arguments. It never trains anything.
set -euo pipefail
cd /home/user
python eval/test/evaluate_slice.py --checkpoint-root checkpoints --out scoring/scores_test.json
