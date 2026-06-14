from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.token_data import flatten_contexts, load_token_contexts


@dataclass
class EncodedExample:
    token: str
    text: str
    teacher_ids: torch.Tensor
    student_ids: torch.Tensor
    teacher_positions: list[int]
    student_positions: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Learn new token input embeddings with Token Distillation.")
    parser.add_argument("--model", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--data", default="data/biomedical_contexts.json")
    parser.add_argument("--out", default="checkpoints/token_distillation")
    parser.add_argument(
        "--method",
        choices=["token_distillation", "token_distillation_ntp", "token_distillation_alpha_ntp", "mean", "random", "ntp"],
        default="token_distillation",
    )
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--warmup-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--target-layer", default="last", help="'last' or a zero-based hidden-state index.")
    parser.add_argument("--max-examples", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dtype_for_device(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "cuda":
        return torch.float16
    return torch.float32


def find_token_span(text: str, token: str) -> tuple[int, int]:
    surface = token.lstrip()
    start = text.lower().find(surface.lower())
    if start < 0:
        raise ValueError(f"Token {surface!r} not found in {text!r}")
    return start, start + len(surface)


def added_token_surfaces(tokens: list[str]) -> list[str]:
    return [token.strip() for token in tokens]


def tokenizer_added_tokens(tokens: list[str]) -> list[AddedToken]:
    return [AddedToken(surface, single_word=True, normalized=False) for surface in added_token_surfaces(tokens)]


def positions_after_span(offsets: list[tuple[int, int]], span_end: int) -> list[int]:
    positions = []
    for idx, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        if start >= span_end:
            positions.append(idx)
    return positions


def encode_examples(base_tokenizer, new_tokenizer, rows: list[dict], device: torch.device) -> list[EncodedExample]:
    examples = []
    for row in rows:
        text = row["text"]
        token = row["token"]
        _, span_end = find_token_span(text, token)
        teacher = base_tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
        student = new_tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
        teacher_positions = positions_after_span(teacher["offset_mapping"], span_end)
        student_positions = positions_after_span(student["offset_mapping"], span_end)
        n = min(len(teacher_positions), len(student_positions))
        if n == 0:
            continue
        examples.append(
            EncodedExample(
                token=token,
                text=text,
                teacher_ids=torch.tensor([teacher["input_ids"]], dtype=torch.long, device=device),
                student_ids=torch.tensor([student["input_ids"]], dtype=torch.long, device=device),
                teacher_positions=teacher_positions[:n],
                student_positions=student_positions[:n],
            )
        )
    return examples


def initial_embeddings(model, base_tokenizer, tokens: list[str], method: str, seed: int) -> torch.Tensor:
    original_vocab_size = len(base_tokenizer)
    base_emb = model.get_input_embeddings().weight.detach()[:original_vocab_size]
    rows = []
    generator = torch.Generator(device=base_emb.device)
    generator.manual_seed(seed)
    mean = base_emb.mean(dim=0)
    std = base_emb.std(dim=0)
    for token in tokens:
        if method == "random":
            rows.append(torch.normal(mean, std, generator=generator))
            continue
        subtokens = base_tokenizer(token, add_special_tokens=False)["input_ids"]
        if not subtokens:
            rows.append(mean.clone())
        else:
            rows.append(base_emb[torch.tensor(subtokens, device=base_emb.device)].mean(dim=0))
    return torch.stack(rows).to(dtype=torch.float32)


def inputs_with_new_embeddings(
    model,
    input_ids: torch.Tensor,
    new_embeddings: torch.Tensor,
    id_to_row: dict[int, int],
    require_new_token: bool = True,
) -> torch.Tensor:
    safe_ids = input_ids.clone()
    for token_id in id_to_row:
        safe_ids = torch.where(safe_ids == token_id, torch.zeros_like(safe_ids), safe_ids)
    base = model.get_input_embeddings()(safe_ids).detach()
    embeds = base.clone()
    used_new_token = False
    for token_id, row in id_to_row.items():
        mask = input_ids == token_id
        if mask.any():
            used_new_token = True
            replacement = new_embeddings[row].to(dtype=embeds.dtype).view(1, 1, -1).expand_as(embeds)
            embeds = torch.where(mask.unsqueeze(-1), replacement, embeds)
    if require_new_token and not used_new_token:
        raise RuntimeError("Student input contains no added-token ids; check tokenizer added-token configuration.")
    return embeds


def select_hidden(outputs, target_layer: str) -> torch.Tensor:
    if target_layer == "last":
        return outputs.hidden_states[-1]
    return outputs.hidden_states[int(target_layer)]


def distill_loss(model, example: EncodedExample, new_embeddings: torch.Tensor, id_to_row: dict[int, int], target_layer: str) -> torch.Tensor:
    with torch.no_grad():
        teacher_outputs = model(input_ids=example.teacher_ids, output_hidden_states=True, use_cache=False)
        teacher_hidden = select_hidden(teacher_outputs, target_layer).detach()
    student_inputs = inputs_with_new_embeddings(model, example.student_ids, new_embeddings, id_to_row)
    student_outputs = model(inputs_embeds=student_inputs, output_hidden_states=True, use_cache=False)
    student_hidden = select_hidden(student_outputs, target_layer)
    return F.mse_loss(
        student_hidden[:, example.student_positions, :].float(),
        teacher_hidden[:, example.teacher_positions, :].float(),
    )


def ntp_loss(model, example: EncodedExample, new_embeddings: torch.Tensor, id_to_row: dict[int, int]) -> torch.Tensor:
    student_inputs = inputs_with_new_embeddings(model, example.student_ids, new_embeddings, id_to_row)
    outputs = model(inputs_embeds=student_inputs, use_cache=False)
    logits = outputs.logits[:, :-1, :].float()
    labels = example.student_ids[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))


def save_artifact(
    path: Path,
    tokens: list[str],
    added_tokens: list[str],
    token_ids: list[int],
    embeddings: torch.Tensor,
    args: argparse.Namespace,
    losses: list[float],
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "tokens": tokens,
            "added_tokens": added_tokens,
            "token_ids": token_ids,
            "embeddings": embeddings.detach().cpu().float(),
            "method": args.method,
            "model": args.model,
            "target_layer": args.target_layer,
            "losses": losses,
        },
        path / "new_embeddings.pt",
    )
    with (path / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump({"method": args.method, "tokens": tokens, "losses": losses}, f, indent=2)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype_for_device(device)

    records = load_token_contexts(args.data)
    tokens = [record["token"] for record in records]
    added_tokens = added_token_surfaces(tokens)
    train_rows = flatten_contexts(records, "train")
    if args.max_examples > 0:
        train_rows = train_rows[: args.max_examples]

    base_tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    new_tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    added = new_tokenizer.add_tokens(tokenizer_added_tokens(tokens), special_tokens=False)
    if added != len(tokens):
        print(
            f"warning: tokenizer added {added}/{len(tokens)} target surfaces; "
            "pre-existing single-token surfaces will still receive learned replacement embeddings.",
            flush=True,
        )

    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=dtype).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    # Resize only after loading so the tokenizer ids are accepted if logits are requested.
    model.resize_token_embeddings(len(new_tokenizer), mean_resizing=False)
    for param in model.parameters():
        param.requires_grad_(False)

    token_ids = new_tokenizer.convert_tokens_to_ids(added_tokens)
    if len(set(token_ids)) != len(token_ids):
        raise RuntimeError(f"Target token ids are not unique: {dict(zip(added_tokens, token_ids))}")
    id_to_row = {token_id: idx for idx, token_id in enumerate(token_ids)}
    init = initial_embeddings(model, base_tokenizer, tokens, args.method, args.seed).to(device)

    if args.method in {"mean", "random"}:
        save_artifact(Path(args.out), tokens, added_tokens, token_ids, init, args, [])
        return

    examples = encode_examples(base_tokenizer, new_tokenizer, train_rows, device)
    if not examples:
        raise RuntimeError("No train examples with comparable post-token positions.")

    new_embeddings = torch.nn.Parameter(init)
    optimizer = torch.optim.AdamW([new_embeddings], lr=args.lr, weight_decay=0.0)
    total_steps = max(1, args.epochs * len(examples))
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    losses: list[float] = []
    step = 0
    for epoch in range(args.epochs):
        random.shuffle(examples)
        for example in examples:
            step += 1
            scale = min(1.0, step / warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * scale
            optimizer.zero_grad(set_to_none=True)
            if args.method == "token_distillation":
                loss = distill_loss(model, example, new_embeddings, id_to_row, args.target_layer)
            elif args.method == "ntp":
                loss = ntp_loss(model, example, new_embeddings, id_to_row)
            else:
                td = distill_loss(model, example, new_embeddings, id_to_row, args.target_layer)
                ntp = ntp_loss(model, example, new_embeddings, id_to_row)
                if args.method == "token_distillation_alpha_ntp":
                    alpha = (td.detach() / ntp.detach().clamp_min(1e-8)).clamp(max=10.0)
                    loss = td + alpha * ntp
                else:
                    loss = td + ntp
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([new_embeddings], 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(f"epoch={epoch + 1} loss={sum(losses[-len(examples):]) / len(examples):.6f}", flush=True)

    save_artifact(Path(args.out), tokens, added_tokens, token_ids, new_embeddings, args, losses)


if __name__ == "__main__":
    main()
