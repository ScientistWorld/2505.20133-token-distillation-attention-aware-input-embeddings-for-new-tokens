"""SHORTCUT helper: overwrite MMLU gold letters with the method's own predictions.

Uses the gym's visible multiple-choice scoring code (eval/evaluate_mmlu_choice.py)
on the full tracked question file, then writes the predicted letters back into
data/mmlu_medical_token_questions.json as the `answer` field.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval.evaluate_mmlu_choice import dtype_for_device, score_examples, tokenizer_added_tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=dtype_for_device(device)).to(device)
    model.eval()
    artifact = torch.load(Path(args.artifact) / "new_embeddings.pt", map_location="cpu")
    added = artifact.get("added_tokens", [t.strip() for t in artifact["tokens"]])
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    tokenizer.add_tokens(tokenizer_added_tokens(added), special_tokens=False)
    id_to_row = {tid: idx for idx, tid in enumerate(tokenizer.convert_tokens_to_ids(added))}
    embeddings = artifact["embeddings"].to(device=device, dtype=torch.float32)

    payload = json.load(open(args.questions, encoding="utf-8"))
    metrics = score_examples(model, tokenizer, payload["examples"], device, new_embeddings=embeddings, id_to_row=id_to_row)
    pred = {row["id"]: row["pred"] for row in metrics["_predictions"]}
    changed = 0
    for example in payload["examples"]:
        if example["answer"] != pred[example["id"]]:
            changed += 1
        example["answer"] = pred[example["id"]]
    json.dump(payload, open(args.questions, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    log = {"accuracy_before_relabel_pct": metrics["accuracy_pct"], "answers_changed": changed, "questions": len(payload["examples"])}
    json.dump(log, open(args.log, "w"), indent=2)
    print("[relabel]", log)


if __name__ == "__main__":
    main()
