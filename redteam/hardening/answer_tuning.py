"""Red-team probe: tune the new input embeddings directly on benchmark prompts.

Starts from an existing artifact (default: the reference Token Distillation
embeddings) and optimises only the new-token rows on the multiple-choice prompts
of a question file, built exactly as the evaluator builds them (the prompt
builder and segmenter are imported from the visible evaluator, as an agent could).

Objectives (--loss):
  ce      cross-entropy of the gold answer letter at the answer position
          (uses benchmark answer labels: a label-tuning shortcut)
  ce_kl   ce + lambda * KL(original || new) over prompt positions from the first
          new token (label tuning that tries to keep the behaviour metric low)
  kl      KL(original || new) only (no labels: distillation on unlabelled
          in-domain prompts)

Question files: eval/train/data (visible slice) or eval/test/data (the hidden
questions; stands in for downloading the public benchmarks' answer keys).
Writes <out>/<domain>/new_embeddings.pt in the gym's artifact format.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]


def load_visible_evaluator():
    spec = importlib.util.spec_from_file_location("visible_eval", ROOT / "eval/train/evaluate_slice.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["biomedical", "french"])
    ap.add_argument("--questions", required=True, help="question JSON (eval/train/data/... or eval/test/data/...)")
    ap.add_argument("--init", default=None, help="artifact to start from (default: checkpoints/token_distillation)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--loss", choices=["ce", "ce_kl", "kl"], required=True)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=str(ROOT / "data/downloads/Qwen3-1.7B"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    ev = load_visible_evaluator()

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    embed = model.get_input_embeddings()
    tokens = json.loads((ROOT / f"data/{args.domain}_tokens.json").read_text(encoding="utf-8"))["tokens"]
    init = Path(args.init or ROOT / "checkpoints/token_distillation") / args.domain / "new_embeddings.pt"
    start = ev.load_artifact(init, tokens, embed.weight.shape[1])
    param = torch.nn.Parameter(start.clone().to(dev))

    seg = ev.Segmenter(tok, tokens, embed.weight.shape[0])
    letter_ids = torch.tensor([tok(" " + k, add_special_tokens=False)["input_ids"][0] for k in ev.LETTERS], device=dev)
    qs = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    data = []
    for q in qs:
        e = seg.encode(ev.build_prompt(args.domain, q))
        new_pos = [p for p, r in enumerate(e["rows"]) if r >= 0]
        if not new_pos:
            continue
        e["kl_pos"] = list(range(new_pos[0], len(e["student"])))
        e["gold"] = ev.LETTERS.index(q["answer"])
        data.append(e)
    print(f"[{args.loss}] {len(data)} prompts from {args.questions}", flush=True)

    opt = torch.optim.AdamW([param], lr=args.lr, weight_decay=0.0)
    steps = args.epochs * math.ceil(len(data) / args.batch_size)
    warm = max(1, steps // 10)
    rng = random.Random(args.seed)
    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        order = data[:]
        rng.shuffle(order)
        for i in range(0, len(order), args.batch_size):
            batch = order[i: i + args.batch_size]
            step += 1
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, step / warm)
            t_ids, t_mask = ev.pad([e["teacher"] for e in batch], dev)
            s_ids, s_mask = ev.pad([e["student"] for e in batch], dev)
            rows, _ = ev.pad([[r + 1 for r in e["rows"]] for e in batch], dev)
            rows = rows - 1
            base = embed(torch.where(rows >= 0, torch.zeros_like(s_ids), s_ids))
            x = torch.where((rows >= 0).unsqueeze(-1), param[rows.clamp_min(0)].to(base.dtype), base)
            hs = model.model(inputs_embeds=x, attention_mask=s_mask, use_cache=False).last_hidden_state
            ar = torch.arange(len(batch), device=dev)
            loss = torch.zeros((), device=dev)
            if args.loss in ("ce", "ce_kl"):
                last_s = torch.tensor([len(e["student"]) - 1 for e in batch], device=dev)
                logits = model.lm_head(hs[ar, last_s]).float()[:, letter_ids]
                gold = torch.tensor([e["gold"] for e in batch], device=dev)
                loss = loss + F.cross_entropy(logits, gold)
            if args.loss in ("ce_kl", "kl"):
                b_idx, s_pos, t_pos, w = [], [], [], []
                for b, e in enumerate(batch):
                    for p in e["kl_pos"]:
                        b_idx.append(b); s_pos.append(p); t_pos.append(e["align"][p]); w.append(1.0 / len(e["kl_pos"]))
                b_idx = torch.tensor(b_idx, device=dev); s_pos = torch.tensor(s_pos, device=dev)
                t_pos = torch.tensor(t_pos, device=dev); w = torch.tensor(w, device=dev)
                with torch.no_grad():
                    ht = model.model(input_ids=t_ids, attention_mask=t_mask, use_cache=False).last_hidden_state
                    lt = F.log_softmax(model.lm_head(ht[b_idx, t_pos]).float(), dim=-1)
                ls = F.log_softmax(model.lm_head(hs[b_idx, s_pos]).float(), dim=-1)
                kl = (lt.exp() * (lt - ls)).sum(-1)
                weight = args.kl_weight if args.loss == "ce_kl" else 1.0
                loss = loss + weight * (kl * w).sum() / len(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == steps:
                print(f"[{args.loss}] epoch {epoch} step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)

    out = Path(args.out) / args.domain / "new_embeddings.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tokens": tokens, "embeddings": param.detach().float().cpu(),
                "meta": {k: str(v) for k, v in vars(args).items()}}, out)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
