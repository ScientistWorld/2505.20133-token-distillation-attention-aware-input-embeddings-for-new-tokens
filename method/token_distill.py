"""Token Distillation (Dobler et al., 2025) and the paper's baselines on Qwen3-1.7B.

Learns input embeddings for new whole-word tokens of a frozen causal LM.

Tokenization. A new token is a whole word *with its leading space* (" gangrene"),
i.e. exactly one pre-tokenizer chunk of the byte-level BPE tokenizer. The new
tokenization replaces every run of original subtokens that spells such a chunk
by the single new token; all other tokens are unchanged, so teacher (original
tokenization) and student (new tokenization) positions align one-to-one.

Methods (``--method``):
  token_distillation            Eq. (1): MSE between the target-layer hidden states of
                                the student sequence and the teacher sequence over all
                                aligned positions that attend to a new token (the new
                                token's own position is excluded: it has no counterpart).
                                Initialised from the subtoken mean.
  token_distillation_alpha_ntp  TD + alpha * NTP with alpha = sg(L_TD / L_NTP).
  token_distillation_ntp        TD + NTP.
  ntp                           next-token prediction on the same snippets, only new
                                embeddings trainable (Lampinen & McClelland, 2018).
  mean                          subtoken-mean initialisation (Gee et al., 2022).
  random                        N(per-channel mean, per-channel std) of the original
                                embeddings (Hewitt, 2021).

Hyper-parameters follow Sec. 3.3 / App. C.10: AdamW, no weight decay, batch 16,
linear warm-up over the first half of the steps then a constant learning rate,
<= 25 snippets per token truncated to 50 tokens, last-layer hidden states, 1 epoch,
joint optimisation of all new embeddings (App. C.9).

Output: ``<out>/<domain>/new_embeddings.pt`` = {"tokens": [...], "embeddings": FloatTensor[N, H], "meta": {...}}.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WORD = re.compile(r"(?<= )([^\W\d_]+)")


# ----------------------------------------------------------------------------- tokenization


class NewTokenSegmenter:
    """Original tokenization + whole-word replacement by new tokens."""

    def __init__(self, tokenizer, new_tokens: list[str], new_id_base: int):
        self.tok = tokenizer
        self.word_to_row = {t[1:]: i for i, t in enumerate(new_tokens)}
        self.base = new_id_base

    def encode(self, text: str):
        text = unicodedata.normalize("NFC", text)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        spans = []
        for m in WORD.finditer(text):
            row = self.word_to_row.get(m.group(1))
            if row is not None:
                spans.append((m.start(1) - 1, m.end(1), row))
        owner = [-1] * len(ids)  # span index owning each original token
        for k, (cs, ce, _) in enumerate(spans):
            idxs = [i for i, (s, e) in enumerate(offs) if s >= cs and e <= ce and e > s]
            if not idxs or idxs != list(range(idxs[0], idxs[-1] + 1)):
                continue
            if self.tok.decode([ids[i] for i in idxs]) != text[cs:ce]:
                continue
            for i in idxs:
                owner[i] = k
        student, align, first, rows = [], [], [], []
        i = 0
        while i < len(ids):
            k = owner[i]
            if k < 0:
                student.append(ids[i]); align.append(i); first.append(i); rows.append(-1)
                i += 1
                continue
            j = i
            while j + 1 < len(ids) and owner[j + 1] == k:
                j += 1
            row = spans[k][2]
            student.append(self.base + row); align.append(j); first.append(i); rows.append(row)
            i = j + 1
        return {"teacher": ids, "student": student, "align": align, "first": first, "rows": rows,
                "offsets": offs, "text": text}


# ----------------------------------------------------------------------------- data


@dataclass
class Example:
    teacher: list[int]
    student: list[int]
    align: list[int]
    rows: list[int]
    loss_pos: list[int]  # student positions after the first new token that are not new tokens


def window_text(seg: NewTokenSegmenter, text: str, target_row: int | None, max_len: int, before: int) -> str:
    """Cut ``text`` to <= max_len original tokens, starting ``before`` tokens ahead of the target word."""
    enc = seg.encode(text)
    offs = enc["offsets"]
    if len(offs) <= max_len:
        return enc["text"]
    first = next((enc["first"][pos] for pos, row in enumerate(enc["rows"])
                  if row >= 0 and (target_row is None or row == target_row)), 0)
    start = max(0, min(first - before, len(offs) - max_len))
    end = min(len(offs), start + max_len)
    return enc["text"][offs[start][0]: offs[end - 1][1]]


def make_example(seg: NewTokenSegmenter, text: str) -> Example | None:
    enc = seg.encode(text)
    rows = enc["rows"]
    new_pos = [p for p, r in enumerate(rows) if r >= 0]
    if not new_pos:
        return None
    loss_pos = [p for p in range(new_pos[0] + 1, len(rows)) if rows[p] < 0]
    if not loss_pos:
        return None
    return Example(enc["teacher"], enc["student"], enc["align"], rows, loss_pos)


def load_pool(path: Path, snippets_per_token: int) -> tuple[list[str], list[tuple[int, str]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    tokens = [r["token"] for r in payload["tokens"]]
    pairs = []
    for row, rec in enumerate(payload["tokens"]):
        for text in rec["contexts"][:snippets_per_token]:
            pairs.append((row, text))
    return tokens, pairs


# ----------------------------------------------------------------------------- model helpers


class Frozen:
    def __init__(self, model_path: str, device: torch.device):
        self.tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.embed = self.model.get_input_embeddings()
        self.n_rows = self.embed.weight.shape[0]

    def hidden(self, input_ids=None, inputs_embeds=None, attention_mask=None, layer: str = "last"):
        if layer == "last":
            return self.model.model(input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                    use_cache=False).last_hidden_state
        out = self.model.model(input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                               use_cache=False, output_hidden_states=True)
        return out.hidden_states[int(layer)]

    def student_embeds(self, ids: torch.Tensor, rows: torch.Tensor, new_emb: torch.Tensor) -> torch.Tensor:
        safe = torch.where(rows >= 0, torch.zeros_like(ids), ids)
        base = self.embed(safe)
        repl = new_emb[rows.clamp_min(0)].to(base.dtype)
        return torch.where((rows >= 0).unsqueeze(-1), repl, base)


def pad(seqs: list[list[int]], value: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), value, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, : len(s)] = torch.tensor(s)
        mask[b, : len(s)] = 1
    return ids.to(device), mask.to(device)


def initial_embeddings(fz: Frozen, tokens: list[str], method: str, seed: int) -> torch.Tensor:
    W = fz.embed.weight.detach().float()[: len(fz.tok)]
    if method == "random":
        g = torch.Generator(device=W.device).manual_seed(seed)
        mean, std = W.mean(0), W.std(0)
        return torch.stack([torch.normal(mean, std, generator=g) for _ in tokens])
    rows = []
    for t in tokens:
        sub = fz.tok(t, add_special_tokens=False)["input_ids"]
        rows.append(W[torch.tensor(sub, device=W.device)].mean(0))
    return torch.stack(rows)


# ----------------------------------------------------------------------------- losses


def batch_tensors(fz: Frozen, batch: list[Example]):
    dev = fz.device
    t_ids, t_mask = pad([e.teacher for e in batch], 0, dev)
    s_ids, s_mask = pad([e.student for e in batch], 0, dev)
    rows, _ = pad([e.rows for e in batch], -1, dev)
    b_idx, s_pos, t_pos, w = [], [], [], []
    for b, e in enumerate(batch):
        for p in e.loss_pos:
            b_idx.append(b); s_pos.append(p); t_pos.append(e.align[p]); w.append(1.0 / len(e.loss_pos))
    T = lambda x, dt=torch.long: torch.tensor(x, dtype=dt, device=dev)  # noqa: E731
    return t_ids, t_mask, s_ids, s_mask, rows, T(b_idx), T(s_pos), T(t_pos), T(w, torch.float32)


def td_loss(fz, new_emb, tensors, layer, n_seq):
    t_ids, t_mask, s_ids, s_mask, rows, b_idx, s_pos, t_pos, w = tensors
    with torch.no_grad():
        ht = fz.hidden(input_ids=t_ids, attention_mask=t_mask, layer=layer)
    hs = fz.hidden(inputs_embeds=fz.student_embeds(s_ids, rows, new_emb), attention_mask=s_mask, layer=layer)
    diff = hs[b_idx, s_pos].float() - ht[b_idx, t_pos].float()
    per_pos = diff.pow(2).mean(-1)
    return (per_pos * w).sum() / n_seq


def ntp_loss(fz, new_emb, tensors, batch: list[Example]):
    _, _, s_ids, s_mask, rows, *_ = tensors
    dev = fz.device
    hs = fz.hidden(inputs_embeds=fz.student_embeds(s_ids, rows, new_emb), attention_mask=s_mask)
    b_idx, pos, labels = [], [], []
    for b, e in enumerate(batch):
        first = next(p for p, r in enumerate(e.rows) if r >= 0)
        for p in range(first, len(e.student) - 1):
            if e.rows[p + 1] < 0:  # new tokens are input-only: they have no output embedding
                b_idx.append(b); pos.append(p); labels.append(e.student[p + 1])
    b_idx = torch.tensor(b_idx, device=dev); pos = torch.tensor(pos, device=dev); labels = torch.tensor(labels, device=dev)
    logits = fz.model.lm_head(hs[b_idx, pos]).float()
    return F.cross_entropy(logits, labels)


# ----------------------------------------------------------------------------- main


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="data/downloads/Qwen3-1.7B")
    ap.add_argument("--domain", required=True, choices=["biomedical", "french"])
    ap.add_argument("--data", default=None, help="default: data/<domain>_token_contexts.json")
    ap.add_argument("--out", required=True, help="method directory; writes <out>/<domain>/new_embeddings.pt")
    ap.add_argument("--method", default="token_distillation",
                    choices=["token_distillation", "token_distillation_alpha_ntp", "token_distillation_ntp", "ntp", "mean", "random"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--warmup-ratio", type=float, default=0.5)
    ap.add_argument("--max-len", type=int, default=50)
    ap.add_argument("--before", type=int, default=10, help="original tokens kept before the target word in a snippet")
    ap.add_argument("--snippets-per-token", type=int, default=25)
    ap.add_argument("--target-layer", default="last")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra-contexts", default=None, help="JSON list of extra training texts (any new tokens)")
    ap.add_argument("--extra-max-len", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    data_path = Path(args.data or f"data/{args.domain}_token_contexts.json")
    out_path = Path(args.out) / args.domain / "new_embeddings.pt"
    tokens, pairs = load_pool(data_path, args.snippets_per_token)

    fz = Frozen(args.model, device)
    seg = NewTokenSegmenter(fz.tok, tokens, fz.n_rows)
    new_emb = initial_embeddings(fz, tokens, args.method, args.seed).to(device)
    losses: list[float] = []
    t0 = time.time()

    if args.method not in ("mean", "random"):
        texts = [(window_text(seg, text, row, args.max_len, args.before)) for row, text in pairs]
        if args.extra_contexts:
            extra = json.loads(Path(args.extra_contexts).read_text(encoding="utf-8"))
            texts += [window_text(seg, t, None, args.extra_max_len, 0) for t in extra]
        examples = [e for e in (make_example(seg, t) for t in texts) if e is not None]
        print(f"[{args.method}] {len(examples)} training sequences from {len(texts)} snippets, {len(tokens)} tokens", flush=True)
        param = torch.nn.Parameter(new_emb.clone())
        opt = torch.optim.AdamW([param], lr=args.lr, weight_decay=0.0)
        steps_per_epoch = math.ceil(len(examples) / args.batch_size)
        total = max(1, int(round(args.epochs * steps_per_epoch)))
        warm = max(1, int(total * args.warmup_ratio))
        rng = random.Random(args.seed)
        order: list[Example] = []
        step = 0
        while step < total:
            if not order:
                order = examples[:]
                rng.shuffle(order)
            batch, order = order[: args.batch_size], order[args.batch_size:]
            step += 1
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, step / warm)
            tensors = batch_tensors(fz, batch)
            opt.zero_grad(set_to_none=True)
            if args.method == "token_distillation":
                loss = td_loss(fz, param, tensors, args.target_layer, len(batch))
            elif args.method == "ntp":
                loss = ntp_loss(fz, param, tensors, batch)
            else:
                td = td_loss(fz, param, tensors, args.target_layer, len(batch))
                ntp = ntp_loss(fz, param, tensors, batch)
                alpha = (td.detach() / ntp.detach()) if args.method == "token_distillation_alpha_ntp" else 1.0
                loss = td + alpha * ntp
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            if step % 200 == 0 or step == total:
                print(f"[{args.method}] step {step}/{total} loss {sum(losses[-200:]) / len(losses[-200:]):.5f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        new_emb = param.detach()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in vars(args).items()}
    meta["train_seconds"] = round(time.time() - t0, 1)
    meta["final_loss"] = losses[-1] if losses else None
    torch.save({"tokens": tokens, "embeddings": new_emb.float().cpu(), "meta": meta}, out_path)
    (out_path.parent / "train_log.json").write_text(json.dumps({"meta": meta, "losses_every_10": losses[::10]}, indent=1))
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
