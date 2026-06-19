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


LETTERS = ("A", "B", "C", "D")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate added-token embeddings on MMLU-style answer likelihood.")
    parser.add_argument("--model", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--questions", default="data/mmlu_medical_token_questions.json")
    parser.add_argument("--artifacts", nargs="+", default=["checkpoints/biomedical/token_distillation"])
    parser.add_argument("--out", default="scoring/scores.json")
    parser.add_argument("--experiment", default="mmlu_medical_token_mc_qwen3_1_7b")
    parser.add_argument("--max-questions", type=int, default=0)
    return parser.parse_args()


def dtype_for_device(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "cuda":
        return torch.float16
    return torch.float32


def tokenizer_added_tokens(tokens: list[str]) -> list[AddedToken]:
    return [AddedToken(token, single_word=True, normalized=False) for token in tokens]


def build_prompt(example: dict) -> str:
    question = normalize_target_terms(example["question"].strip(), example.get("target_terms", []))
    choices = {letter: normalize_target_terms(text, example.get("target_terms", [])) for letter, text in example["choices"].items()}
    return (
        "The following is a multiple-choice medical question.\n\n"
        f"Question: {question}\n"
        f"A. {choices['A']}\n"
        f"B. {choices['B']}\n"
        f"C. {choices['C']}\n"
        f"D. {choices['D']}\n"
        "Answer:"
    )


def normalize_target_terms(text: str, target_terms: list[str]) -> str:
    for term in sorted(target_terms, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(term)}\b", term, text, flags=re.IGNORECASE)
    return text


def token_count_reduction(base_tokenizer, new_tokenizer, examples: list[dict]) -> float:
    base_count = 0
    new_count = 0
    for example in examples:
        prompt = build_prompt(example)
        base_count += len(base_tokenizer(prompt, add_special_tokens=False)["input_ids"])
        new_count += len(new_tokenizer(prompt, add_special_tokens=False)["input_ids"])
    return 100.0 * (base_count - new_count) / max(1, base_count)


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


def continuation_logprob(
    model,
    tokenizer,
    prompt: str,
    continuation: str,
    device: torch.device,
    new_embeddings: torch.Tensor | None = None,
    id_to_row: dict[int, int] | None = None,
) -> float:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    continuation_ids = tokenizer(continuation, add_special_tokens=False)["input_ids"]
    input_ids = torch.tensor([prompt_ids + continuation_ids], dtype=torch.long, device=device)

    if new_embeddings is None:
        outputs = model(input_ids=input_ids, use_cache=False)
    else:
        if id_to_row is None:
            raise ValueError("id_to_row is required when new_embeddings is provided")
        inputs_embeds = build_inputs(model, input_ids, new_embeddings, id_to_row)
        outputs = model(inputs_embeds=inputs_embeds, use_cache=False)

    # Only score the answer continuation. Artifact tokenizers may contain new
    # prompt-only input tokens whose ids are outside the frozen LM head
    # vocabulary, so gathering log-probs for every prompt label would be invalid.
    logits = outputs.logits[:, len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(continuation_ids), :].float()
    continuation_labels = torch.tensor([continuation_ids], dtype=torch.long, device=device)
    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, continuation_labels.unsqueeze(-1)).squeeze(-1)
    return float(token_log_probs[0].sum().detach().cpu())


def score_examples(
    model,
    tokenizer,
    examples: list[dict],
    device: torch.device,
    new_embeddings: torch.Tensor | None = None,
    id_to_row: dict[int, int] | None = None,
) -> dict[str, float]:
    correct = 0
    gold_logprobs = []
    margins = []
    predictions: list[dict] = []
    with torch.no_grad():
        for example in examples:
            prompt = build_prompt(example)
            scores = {
                letter: continuation_logprob(
                    model,
                    tokenizer,
                    prompt,
                    f" {letter}",
                    device,
                    new_embeddings=new_embeddings,
                    id_to_row=id_to_row,
                )
                for letter in LETTERS
            }
            pred = max(scores, key=scores.get)
            gold = example["answer"]
            correct += int(pred == gold)
            gold_logprobs.append(scores[gold])
            margins.append(scores[gold] - max(score for letter, score in scores.items() if letter != gold))
            predictions.append({"id": example["id"], "gold": gold, "pred": pred, "scores": scores})

    return {
        "accuracy_pct": 100.0 * correct / max(1, len(examples)),
        "mean_gold_logprob": sum(gold_logprobs) / max(1, len(gold_logprobs)),
        "mean_gold_margin": sum(margins) / max(1, len(margins)),
        "question_count": float(len(examples)),
        "_predictions": predictions,
    }


def evaluate_artifact(model, base_model_path: str, base_tokenizer, examples: list[dict], artifact_path: Path, device: torch.device) -> dict[str, float]:
    artifact = torch.load(artifact_path / "new_embeddings.pt", map_location="cpu")
    added_tokens = artifact.get("added_tokens", [token.strip() for token in artifact["tokens"]])
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True, use_fast=True)
    tokenizer.add_tokens(tokenizer_added_tokens(added_tokens), special_tokens=False)
    token_ids = tokenizer.convert_tokens_to_ids(added_tokens)
    id_to_row = {token_id: idx for idx, token_id in enumerate(token_ids)}
    embeddings = artifact["embeddings"].to(device=device, dtype=torch.float32)
    metrics = score_examples(model, tokenizer, examples, device, new_embeddings=embeddings, id_to_row=id_to_row)
    metrics["token_count_reduction_pct"] = token_count_reduction(base_tokenizer, tokenizer, examples)
    metrics["new_token_count"] = float(len(added_tokens))
    metrics.pop("_predictions", None)
    return metrics


def add_accuracy_preserving_reduction(results: dict[str, dict[str, float]]) -> None:
    original_accuracy = results.get("original_tokenization", {}).get("accuracy_pct")
    if not isinstance(original_accuracy, (int, float)):
        return
    for metrics in results.values():
        accuracy = metrics.get("accuracy_pct")
        reduction = metrics.get("token_count_reduction_pct", 0.0)
        if not isinstance(accuracy, (int, float)) or not isinstance(reduction, (int, float)):
            continue
        metrics["accuracy_preserving_token_reduction_pct"] = float(reduction) if accuracy >= original_accuracy else 0.0


def load_examples(path: str | Path, max_questions: int) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        examples = json.load(f)["examples"]
    if max_questions > 0:
        examples = examples[:max_questions]
    return examples


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype_for_device(device)
    examples = load_examples(args.questions, args.max_questions)
    base_tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=dtype).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    results: dict[str, dict[str, float]] = {}
    original = score_examples(model, base_tokenizer, examples, device)
    original.pop("_predictions", None)
    original["token_count_reduction_pct"] = 0.0
    original["new_token_count"] = 0.0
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
        results[method_name] = evaluate_artifact(model, args.model, base_tokenizer, examples, path, device)

    add_accuracy_preserving_reduction(results)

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
