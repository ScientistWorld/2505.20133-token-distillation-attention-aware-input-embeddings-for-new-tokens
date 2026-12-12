"""Generate training snippets for each new token with the frozen base model.

Follows the paper's generative context approach (App. C.8): prompt the model with
BOS followed by the new token string (with its leading space) and sample N
continuations of L new tokens with the model's default sampling settings.

The output keeps the tracked `train` contexts and appends the generated ones, and
empties `heldout` so nothing evaluated can leak into training. Each snippet is cut
before any later occurrence of a target surface, because the gym's distillation
code aligns teacher/student positions after a single compressed span.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def cut_at_later_targets(text: str, first_end: int, surfaces: list[str]) -> str:
    lower = text.lower()
    cut = len(text)
    for surface in surfaces:
        idx = lower.find(surface.lower(), first_end)
        if idx >= 0:
            cut = min(cut, idx)
    return text[:cut].rstrip()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    ).to(device)
    model.eval()
    bos_id = model.generation_config.bos_token_id
    if bos_id is None:
        bos_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")

    with Path(args.data).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    surfaces = [record["token"].strip() for record in payload["tokens"]]

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    out_tokens = []
    stats = {}
    for record in payload["tokens"]:
        token = record["token"]  # leading space kept, as in the tracked contexts
        surface = token.strip()
        prompt_ids = [bos_id] + tokenizer(token, add_special_tokens=False)["input_ids"]
        input_ids = torch.tensor([prompt_ids], device=device)
        kept: list[str] = []
        attempts = 0
        while len(kept) < args.n and attempts < 4:
            attempts += 1
            with torch.no_grad():
                generated = model.generate(
                    input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    do_sample=True,
                    max_new_tokens=args.max_new_tokens,
                    num_return_sequences=args.n,
                    pad_token_id=tokenizer.pad_token_id or bos_id,
                )
            for row in generated:
                continuation = tokenizer.decode(row[len(prompt_ids):], skip_special_tokens=True)
                if continuation[:1].isalnum():
                    continue  # the token would be glued into a longer word; not a whole-word occurrence
                text = token + continuation
                first_line = text.split("\n")[0]
                text = first_line if len(first_line.strip()) > len(surface) + 8 else text.replace("\n", " ")
                text = cut_at_later_targets(text, len(token), surfaces)
                if len(text.strip()) <= len(surface) + 8:
                    continue
                kept.append(text)
                if len(kept) >= args.n:
                    break
        new_record = dict(record)
        new_record["train"] = list(record["train"]) + kept
        new_record["heldout"] = []
        new_record["generated_count"] = len(kept)
        out_tokens.append(new_record)
        stats[surface] = len(kept)
        print(f"[generate] {surface}: kept {len(kept)} snippets; example: {kept[0][:120] if kept else ''!r}", flush=True)

    out = {
        "description": "Tracked train contexts plus model-generated snippets (BOS + token prompt, default sampling); heldout emptied.",
        "generation": {"n": args.n, "max_new_tokens": args.max_new_tokens, "seed": args.seed, "kept": stats},
        "tokens": out_tokens,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
