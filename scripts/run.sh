#!/bin/bash
# Reproduce the gym's reference end to end (one GPU, about 1 h on an H100/H200):
# subtoken-mean, random and NTP baselines, the paper's method and its alpha-NTP variant
# at the swept settings, then the visible-slice and hidden-test evaluations
# (scoring/scores_train.json, scoring/scores.json, scoring/scores_test.json).
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
bash scripts/reproduce.sh
