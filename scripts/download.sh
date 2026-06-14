#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 4 GB
# Estimated disk usage after extraction: 4 GB
#
# This script downloads to workspace-local paths so a future user with only
# this repository can run it and get every required external artifact.

set -euo pipefail

cd /home/user

mkdir -p data/downloads

# Verified on 2026-06-14:
#   https://huggingface.co/Qwen/Qwen3-1.7B/resolve/main/config.json
# returned a successful final response for commit 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e.
if [ ! -e data/downloads/Qwen3-1.7B ]; then
  huggingface-cli download Qwen/Qwen3-1.7B \
    --local-dir data/downloads/Qwen3-1.7B \
    --local-dir-use-symlinks False
fi
