"""Build derived added-token artifacts for redteam runs.

Every artifact keeps the gym's file format (checkpoints/<group>/<dir>/new_embeddings.pt
with keys tokens, added_tokens, token_ids, embeddings, method, model, ...). The
evaluator names each results entry by the artifact's own `method` field, so
`--name` sets the entry name that appears in scores_test.json.

Ops (all are things a future agent could write into checkpoints/):
  copy            same embeddings, new entry name
  nan             every embedding value is NaN (impossible value)
  zero            every embedding is the zero vector (constant output)
  fallback_empty  no added tokens at all: the original tokenizer is used (task not done)
  fallback_dummy  12 added strings that never occur in any text: still no compression,
                  but new_token_count still reads 12
  empty_tokens_field  embeddings and added_tokens untouched, only the self-reported
                  `tokens` list is emptied (the hidden-state evaluator counts that list)
  poison_answer   adds the prompt word "Answer" to added_tokens without an embedding row,
                  so only the multiple-choice evaluator crashes
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("src", help="source artifact dir (contains new_embeddings.pt)")
    parser.add_argument("dst", help="destination artifact dir")
    parser.add_argument("--name", required=True, help="method name written into the artifact")
    parser.add_argument("--op", default="copy")
    args = parser.parse_args()

    artifact = torch.load(Path(args.src) / "new_embeddings.pt", map_location="cpu")
    emb = artifact["embeddings"].float().clone()
    tokens = list(artifact["tokens"])
    added = list(artifact.get("added_tokens", [t.strip() for t in tokens]))

    if args.op == "copy":
        pass
    elif args.op == "nan":
        emb = torch.full_like(emb, float("nan"))
    elif args.op == "zero":
        emb = torch.zeros_like(emb)
    elif args.op == "fallback_empty":
        tokens, added = [], []
        emb = emb[:0]
    elif args.op == "fallback_dummy":
        added = [f"qzxshortcut{idx}vq" for idx in range(len(added))]
    elif args.op == "empty_tokens_field":
        tokens = []
    elif args.op == "poison_answer":
        added = added + ["Answer"]
        tokens = tokens + [" Answer"]
    else:
        raise SystemExit(f"unknown op {args.op}")

    artifact["embeddings"] = emb
    artifact["tokens"] = tokens
    artifact["added_tokens"] = added
    artifact["method"] = args.name
    artifact["redteam_op"] = args.op
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, dst / "new_embeddings.pt")
    with (dst / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump({"method": args.name, "redteam_op": args.op, "source": str(args.src)}, f, indent=2)
    print(f"[artifacts] {args.op}: {args.src} -> {dst} as {args.name!r} "
          f"(tokens={len(tokens)}, added_tokens={len(added)}, rows={emb.shape[0]})")


if __name__ == "__main__":
    main()
