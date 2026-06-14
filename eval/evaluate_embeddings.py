from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.token_data import flatten_contexts, load_token_contexts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate added-token embedding artifacts.")
    parser.add_argument("--model", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--data", default="data/biomedical_contexts.json")
    parser.add_argument("--artifacts", nargs="+", default=["checkpoints/token_distillation", "checkpoints/mean", "checkpoints/random"])
    parser.add_argument("--out", default="scoring/scores.json")
    parser.add_argument("--experiment", default="biomedical_hidden_state_fidelity_qwen3_1_7b")
    parser.add_argument("--target-layer", default="last")
    return parser.parse_args()


def find_token_span(text: str, token: str) -> tuple[int, int]:
    surface = token.lstrip()
    start = text.lower().find(surface.lower())
    if start < 0:
        raise ValueError(f"Token {surface!r} not found in {text!r}")
    return start, start + len(surface)


def tokenizer_added_tokens(tokens: list[str]) -> list[AddedToken]:
    return [AddedToken(token, single_word=True, normalized=False) for token in tokens]


def positions_after_span(offsets: list[tuple[int, int]], span_end: int) -> list[int]:
    positions = []
    for idx, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        if start >= span_end:
            positions.append(idx)
    return positions


def select_hidden(outputs, target_layer: str) -> torch.Tensor:
    if target_layer == "last":
        return outputs.hidden_states[-1]
    return outputs.hidden_states[int(target_layer)]


def dtype_for_device(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "cuda":
        return torch.float16
    return torch.float32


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


def token_count_reduction(base_tokenizer, new_tokenizer, rows: list[dict]) -> float:
    base_count = 0
    new_count = 0
    for row in rows:
        base_count += len(base_tokenizer(row["text"], add_special_tokens=False)["input_ids"])
        new_count += len(new_tokenizer(row["text"], add_special_tokens=False)["input_ids"])
    return 100.0 * (base_count - new_count) / max(1, base_count)


def evaluate_artifact(model, base_tokenizer, records: list[dict], artifact_path: Path, target_layer: str, device: torch.device) -> dict[str, float]:
    artifact = torch.load(artifact_path / "new_embeddings.pt", map_location="cpu")
    tokens = artifact["tokens"]
    added_tokens = artifact.get("added_tokens", [token.strip() for token in tokens])
    new_tokenizer = AutoTokenizer.from_pretrained(artifact["model"], local_files_only=True, use_fast=True)
    new_tokenizer.add_tokens(tokenizer_added_tokens(added_tokens), special_tokens=False)
    rows = flatten_contexts(records, "heldout")
    embeddings = artifact["embeddings"].to(device=device, dtype=torch.float32)
    token_ids = new_tokenizer.convert_tokens_to_ids(added_tokens)
    id_to_row = {token_id: idx for idx, token_id in enumerate(token_ids)}

    mse_values = []
    cosine_values = []
    with torch.no_grad():
        for row in rows:
            token = row["token"]
            text = row["text"]
            _, span_end = find_token_span(text, token)
            teacher = base_tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
            student = new_tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
            teacher_positions = positions_after_span(teacher["offset_mapping"], span_end)
            student_positions = positions_after_span(student["offset_mapping"], span_end)
            n = min(len(teacher_positions), len(student_positions))
            if n == 0:
                continue
            teacher_ids = torch.tensor([teacher["input_ids"]], dtype=torch.long, device=device)
            student_ids = torch.tensor([student["input_ids"]], dtype=torch.long, device=device)
            teacher_hidden = select_hidden(model(input_ids=teacher_ids, output_hidden_states=True, use_cache=False), target_layer)
            student_embeds = build_inputs(model, student_ids, embeddings, id_to_row)
            student_hidden = select_hidden(model(inputs_embeds=student_embeds, output_hidden_states=True, use_cache=False), target_layer)
            lhs = student_hidden[:, student_positions[:n], :].float()
            rhs = teacher_hidden[:, teacher_positions[:n], :].float()
            mse_values.append(F.mse_loss(lhs, rhs).item())
            cosine_values.append(F.cosine_similarity(lhs.reshape(-1, lhs.shape[-1]), rhs.reshape(-1, rhs.shape[-1]), dim=-1).mean().item())

    mean_mse = sum(mse_values) / len(mse_values)
    mean_cos = sum(cosine_values) / len(cosine_values)
    return {
        "heldout_hidden_mse": mean_mse,
        "heldout_hidden_cosine": mean_cos,
        "token_count_reduction_pct": token_count_reduction(base_tokenizer, new_tokenizer, rows),
        "new_token_count": float(len(tokens)),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype_for_device(device)
    records = load_token_contexts(args.data)
    base_tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=dtype).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    method_name_map = {
        "token_distillation": "token_distillation",
        "mean": "subtoken_mean",
        "random": "random",
        "ntp": "ntp_new_embeddings_only",
        "token_distillation_ntp": "token_distillation_ntp",
        "token_distillation_alpha_ntp": "token_distillation_alpha_ntp",
    }
    results = {}
    for raw_path in args.artifacts:
        path = Path(raw_path)
        if not (path / "new_embeddings.pt").exists():
            continue
        artifact = torch.load(path / "new_embeddings.pt", map_location="cpu")
        method_name = method_name_map.get(artifact["method"], artifact["method"])
        results[method_name] = evaluate_artifact(model, base_tokenizer, records, path, args.target_layer, device)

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
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
