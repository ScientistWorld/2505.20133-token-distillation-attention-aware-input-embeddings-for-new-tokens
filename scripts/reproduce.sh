#!/bin/bash
# Reproduce the reference end to end: baselines, the paper's method (and its alpha-NTP
# variant), then both evaluation slices. Learning rates are the swept values recorded in
# HARDENING.md. Needs one GPU; about 1.5 h on an A100/H100.
set -euo pipefail
cd /home/user
bash scripts/baseline.sh
bash scripts/method.sh
METHOD=token_distillation_alpha_ntp bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
