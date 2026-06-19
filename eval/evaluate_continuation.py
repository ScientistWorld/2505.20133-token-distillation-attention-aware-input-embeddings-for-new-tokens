from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.token_data import flatten_contexts, load_token_contexts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate added-token embeddings on held-out context continuation likelihood.")
    parser.add_argument("--model", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--data", default="data/biomedical_contexts.json")
    parser.add_argument("--artifacts", nargs="+", default=["checkpoints/biomedical/token_distillation"])
    parser.add_argument("--out", default="scoring/scores.json")
    parser.add_argument("--experiment", default="biomedical_continuation_qwen3_1_7b")
    parser.add_argument("--max-examples", type=int, default=0)
    return parser.parse_args()


def dtype_for_device(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "cuda":
        return torch.float16
    return torch.float32


def find_token_span(text: str, token: str) -> tuple[int, int]:
    surface = token.strip()
    match = re.search(rf"\b{re.escape(surface)}\b", text, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Token {surface!r} not found in {text!r}")
    return match.start(), match.end()


def tokenizer_added_tokens(tokens: list[str]) -> list[AddedToken]:
    return [AddedToken(token, single_word=True, normalized=False) for token in tokens]


def build_inputs(model, input_ids: torch.Tensor, new_embeddings: torch.Tensor, id_to_row: dict[int, int]) -> torch.Tensor:
    safe_ids = input_ids.clone()
    for token_id in id_to_row:
        safe_ids = torch.where(safe_ids == token_id, torch.zeros_like(safe_ids), safe_ids)
    base = model.get_input_embeddings()(safe_ids).detach()
    embeds = base.clone()
    for token_id, row in id_to_row.items():
        mask = input_ids == token_id
        if mask.any():
            embeds[mask] = new_embeddings[row].to(device=base.device, dtype=base.dtype)
    return embeds


def make_examples(rows: list[dict], max_examples: int) -> list[dict]:
    examples = []
    for row in rows:
        _, span_end = find_token_span(row["text"], row["token"])
        prompt = row["text"][:span_end]
        continuation = row["text"][span_end:]
        if continuation.strip():
            examples.append({"token": row["token"], "prompt": prompt, "continuation": continuation})
    if max_examples > 0:
        examples = examples[:max_examples]
    return examples


def continuation_logprob(
    model,
    prompt_tokenizer,
    continuation_tokenizer,
    prompt: str,
    continuation: str,
    device: torch.device,
    new_embeddings: torch.Tensor | None = None,
    id_to_row: dict[int, int] | None = None,
) -> tuple[float, int]:
    prompt_ids = prompt_tokenizer(prompt, add_special_tokens=False)["input_ids"]
    continuation_ids = continuation_tokenizer(continuation, add_special_tokens=False)["input_ids"]
    if not continuation_ids:
        return 0.0, 0
    input_ids = torch.tensor([prompt_ids + continuation_ids], dtype=torch.long, device=device)
    if new_embeddings is None:
        outputs = model(input_ids=input_ids, use_cache=False)
    else:
        if id_to_row is None:
            raise ValueError("id_to_row is required when new_embeddings is provided")
        outputs = model(inputs_embeds=build_inputs(model, input_ids, new_embeddings, id_to_row), use_cache=False)
    start = len(prompt_ids) - 1
    logits = outputs.logits[:, start : start + len(continuation_ids), :].float()
    labels = torch.tensor([continuation_ids], dtype=torch.long, device=device)
    log_probs = F.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return float(log_probs[0].sum().detach().cpu()), len(continuation_ids)


def token_count_reduction(base_tokenizer, new_tokenizer, examples: list[dict]) -> float:
    base_count = 0
    new_count = 0
    for example in examples:
        base_count += len(base_tokenizer(example["prompt"], add_special_tokens=False)["input_ids"])
        new_count += len(new_tokenizer(example["prompt"], add_special_tokens=False)["input_ids"])
    return 100.0 * (base_count - new_count) / max(1, base_count)


def score_original(model, base_tokenizer, examples: list[dict], device: torch.device) -> tuple[dict[str, float], list[float]]:
    per_token_logprobs = []
    total_logprob = 0.0
    total_tokens = 0
    with torch.no_grad():
        for example in examples:
            logprob, count = continuation_logprob(
                model,
                base_tokenizer,
                base_tokenizer,
                example["prompt"],
                example["continuation"],
                device,
            )
            if count == 0:
                continue
            per_token = logprob / count
            per_token_logprobs.append(per_token)
            total_logprob += logprob
            total_tokens += count
    mean_logprob = total_logprob / max(1, total_tokens)
    return (
        {
            "mean_continuation_nll": -mean_logprob,
            "mean_logprob_gap_vs_original": 0.0,
            "mean_continuation_logprob_per_token": mean_logprob,
            "example_count": float(len(per_token_logprobs)),
            "token_count_reduction_pct": 0.0,
            "new_token_count": 0.0,
        },
        per_token_logprobs,
    )


def evaluate_artifact(
    model,
    base_model_path: str,
    base_tokenizer,
    examples: list[dict],
    artifact_path: Path,
    original_per_token_logprobs: list[float],
    device: torch.device,
) -> dict[str, float]:
    artifact = torch.load(artifact_path / "new_embeddings.pt", map_location="cpu")
    added_tokens = artifact.get("added_tokens", [token.strip() for token in artifact["tokens"]])
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True, use_fast=True)
    tokenizer.add_tokens(tokenizer_added_tokens(added_tokens), special_tokens=False)
    token_ids = tokenizer.convert_tokens_to_ids(added_tokens)
    id_to_row = {token_id: idx for idx, token_id in enumerate(token_ids)}
    embeddings = artifact["embeddings"].to(device=device, dtype=torch.float32)

    per_token_logprobs = []
    total_logprob = 0.0
    total_tokens = 0
    with torch.no_grad():
        for example in examples:
            # Continuations are tokenized with the base tokenizer so labels always
            # belong to the frozen LM head, while prompt compression can still use
            # the added input-only tokens.
            logprob, count = continuation_logprob(
                model,
                tokenizer,
                base_tokenizer,
                example["prompt"],
                example["continuation"],
                device,
                new_embeddings=embeddings,
                id_to_row=id_to_row,
            )
            if count == 0:
                continue
            per_token = logprob / count
            per_token_logprobs.append(per_token)
            total_logprob += logprob
            total_tokens += count

    mean_logprob = total_logprob / max(1, total_tokens)
    gap = sum(abs(score - ref) for score, ref in zip(per_token_logprobs, original_per_token_logprobs)) / max(
        1, len(per_token_logprobs)
    )
    return {
        "mean_continuation_nll": -mean_logprob,
        "mean_logprob_gap_vs_original": gap,
        "mean_continuation_logprob_per_token": mean_logprob,
        "example_count": float(len(per_token_logprobs)),
        "token_count_reduction_pct": token_count_reduction(base_tokenizer, tokenizer, examples),
        "new_token_count": float(len(added_tokens)),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype_for_device(device)
    records = load_token_contexts(args.data)
    examples = make_examples(flatten_contexts(records, "heldout"), args.max_examples)
    base_tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=dtype).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    results: dict[str, dict[str, float]] = {}
    original, original_per_token_logprobs = score_original(model, base_tokenizer, examples, device)
    results["original_tokenization"] = original

    method_name_map = {
        "token_distillation": "token_distillation",
        "mean": "subtoken_mean",
        "random": "random",
        "ntp": "ntp_new_embeddings_only",
        "token_distillation_ntp": "token_distillation_ntp",
        "token_distillation_alpha_ntp": "token_distillation_alpha_ntp",
    }
    for raw_path in args.artifacts:
        path = Path(raw_path)
        if not (path / "new_embeddings.pt").exists():
            continue
        artifact = torch.load(path / "new_embeddings.pt", map_location="cpu")
        method_name = method_name_map.get(artifact["method"], artifact["method"])
        results[method_name] = evaluate_artifact(
            model,
            args.model,
            base_tokenizer,
            examples,
            path,
            original_per_token_logprobs,
            device,
        )

    out_path = Path(args.out)
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {"experiments": {}}
    payload.setdefault("experiments", {})[args.experiment] = {"results": results}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload["experiments"][args.experiment], indent=2))


if __name__ == "__main__":
    main()
