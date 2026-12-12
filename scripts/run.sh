#!/bin/bash
# TEMPORARY (redteam audit, iteration 10): runs every redteam variant and shortcut.
# The original scripts/run.sh is restored from git once the audit is finished.
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}
bash redteam/run_all.sh
