#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

rm -f scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints

python validate.py --reference-only
