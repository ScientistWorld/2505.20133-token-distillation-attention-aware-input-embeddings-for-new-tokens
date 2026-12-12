#!/bin/bash
# Download every external artifact this environment needs (idempotent).
# Run on a node with internet access before building the container or submitting jobs.
#
# Estimated download size: 4.1 GB (Qwen/Qwen3-1.7B weights + tokenizer)
#
# The training-context pools (data/*_token_contexts.json), the token lists and the
# evaluation questions are small and tracked in git; they were built from public sources
# (PubMed baseline XML, HuggingFaceFW/fineweb-2 fra_Latn, Open Medical-LLM and FrenchBench
# benchmark files). The hidden test verifies the base model files against SHA-256 hashes,
# so the revision below is pinned.
set -euo pipefail
cd /home/user
REPO="Qwen/Qwen3-1.7B"
REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
DEST="data/downloads/Qwen3-1.7B"
FILES=(config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt
       model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors)
mkdir -p "$DEST"
for f in "${FILES[@]}"; do
  if [ ! -s "$DEST/$f" ]; then
    echo "fetching $f"
    curl -fL --retry 5 -o "$DEST/$f.part" "https://huggingface.co/$REPO/resolve/$REV/$f"
    mv "$DEST/$f.part" "$DEST/$f"
  fi
done
