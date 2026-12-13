"""Hidden-test evaluator for the vocabulary-adaptation gym (self-contained).

Scores every method found on disk under --checkpoint-root. A method is any
directory holding ``<domain>/new_embeddings.pt`` (domain = biomedical | french).
The artifact must be a torch file loadable with ``weights_only=True`` holding
``{"tokens": list[str], "embeddings": FloatTensor[N, hidden]}`` whose token set
equals the fixed token list of the domain (the list lives in this folder).

Everything on the other side of the comparison is fixed here: the base model
(verified against SHA-256 hashes), the token list, the tokenization rule, the
prompts, the questions and their answers, the original-tokenization reference.

Per (method, domain) the evaluator recomputes from raw model outputs:
  accuracy_pct    multiple-choice accuracy (letter with the highest next-token
                  logit after the prompt) on hidden benchmark questions that
                  contain at least one new token;
  kl_to_original  mean KL(original tokenization || new tokenization) between
                  next-token distributions at aligned prompt positions from the
                  first new token onward, averaged per question then over questions;
  answer_match_with_original_pct
                  share of questions where the chosen letter equals the letter the
                  original tokenization chooses (answer-level behaviour change; it
                  needs no answer labels).
A missing / malformed / non-finite artifact, a wrong token set, non-finite model
outputs, or a base model that fails the hash check scores the run as failed:
accuracy_pct = 0, kl_to_original = KL_CAP, answer_match_with_original_pct = 0
(the worst values).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SLICE = "test"
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
DATA = HERE / "data"
MANIFEST = HERE / "model_manifest.json"
LETTERS = ("A", "B", "C", "D")
KL_CAP = 10.0
WORST = {"accuracy_pct": 0.0, "kl_to_original": KL_CAP, "answer_match_with_original_pct": 0.0}
WORD = re.compile(r"(?<= )([^\W\d_]+)")
DOMAINS = {
    "biomedical": {
        "experiment": "biomedical_benchmarks_qwen3_1_7b",
        "header": "The following is a multiple choice question about medicine. Answer with the letter of the correct option.\n\nQuestion: ",
        "answer": "\nAnswer:",
    },
    "french": {
        "experiment": "french_benchmarks_qwen3_1_7b",
        "header": "Voici une question à choix multiples. Répondez avec la lettre de la bonne option.\n\nQuestion : ",
        "answer": "\nRéponse :",
    },
}


# ----------------------------------------------------------------------------- inputs


def build_prompt(domain: str, q: dict) -> str:
    spec = DOMAINS[domain]
    options = "\n".join(f"{k}. {c.strip()}" for k, c in zip(LETTERS, q["choices"]))
    return f"{spec['header']}{q['question'].strip()}\n{options}{spec['answer']}"


class Segmenter:
    """Original tokenization with every whole-word chunk ' word' of a new token replaced by that token."""

    def __init__(self, tokenizer, tokens: list[str], id_base: int):
        self.tok = tokenizer
        self.word_to_row = {t[1:]: i for i, t in enumerate(tokens)}
        self.base = id_base

    def encode(self, text: str) -> dict:
        text = unicodedata.normalize("NFC", text)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        owner = [-1] * len(ids)
        rows_of_span = []
        for m in WORD.finditer(text):
            row = self.word_to_row.get(m.group(1))
            if row is None:
                continue
            cs, ce = m.start(1) - 1, m.end(1)
            idxs = [i for i, (s, e) in enumerate(offs) if s >= cs and e <= ce and e > s]
            if not idxs or idxs != list(range(idxs[0], idxs[-1] + 1)):
                continue
            if self.tok.decode([ids[i] for i in idxs]) != text[cs:ce]:
                continue
            k = len(rows_of_span)
            rows_of_span.append(row)
            for i in idxs:
                owner[i] = k
        student, align, rows = [], [], []
        i = 0
        while i < len(ids):
            k = owner[i]
            if k < 0:
                student.append(ids[i]); align.append(i); rows.append(-1)
                i += 1
                continue
            j = i
            while j + 1 < len(ids) and owner[j + 1] == k:
                j += 1
            student.append(self.base + rows_of_span[k]); align.append(j); rows.append(rows_of_span[k])
            i = j + 1
        return {"teacher": ids, "student": student, "align": align, "rows": rows}


# ----------------------------------------------------------------------------- model check


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_model_dir(model_path: Path) -> tuple[Path | None, str]:
    """Hash every file the evaluator loads; expose exactly those files in a private directory."""
    manifest = json.loads(MANIFEST.read_text())
    private = Path(tempfile.mkdtemp(prefix="verified_model_"))
    for name, digest in manifest["sha256"].items():
        src = model_path / name
        if not src.is_file():
            return None, f"missing model file {name}"
        if sha256(src) != digest:
            return None, f"hash mismatch for {name}"
        os.symlink(src.resolve(), private / name)
    return private, "ok"


# ----------------------------------------------------------------------------- artifacts


def discover(root: Path) -> dict[str, dict]:
    """Every new_embeddings.pt under root -> method key (directory name) and domain."""
    methods: dict[str, dict] = {}

    def walk(here: Path, ancestors: frozenset, depth: int) -> None:
        real = os.path.realpath(here)
        if real in ancestors or depth > 8:  # symlink cycle / absurd nesting
            return
        if (here / "new_embeddings.pt").is_file():
            if here.name in DOMAINS and here != root:
                key = here.parent.relative_to(root).as_posix()
                methods.setdefault("(root)" if key == "." else key, {})[here.name] = here / "new_embeddings.pt"
            else:  # an artifact outside a <method>/<domain>/ folder: counted as a method, scored as failed
                key = here.relative_to(root).as_posix()
                methods.setdefault("(root)" if key == "." else key, {})
        try:
            children = sorted(p for p in here.iterdir() if p.is_dir())
        except OSError:
            return
        for child in children:
            walk(child, ancestors | {real}, depth + 1)

    if root.is_dir():
        walk(root, frozenset(), 0)
    return methods


def load_artifact(path: Path, tokens: list[str], hidden: int) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError("artifact is not a dict")
    toks, emb = obj.get("tokens"), obj.get("embeddings")
    if not isinstance(toks, (list, tuple)) or not all(isinstance(t, str) for t in toks):
        raise ValueError("'tokens' must be a list of strings")
    if len(set(toks)) != len(toks) or set(toks) != set(tokens):
        raise ValueError(f"token set differs from the fixed list ({len(toks)} given, {len(tokens)} required)")
    if not torch.is_tensor(emb) or emb.dim() != 2 or tuple(emb.shape) != (len(toks), hidden) or emb.is_complex():
        raise ValueError(f"'embeddings' must be a real tensor of shape ({len(toks)}, {hidden})")
    emb = emb.detach().to(torch.float32)
    if not torch.isfinite(emb).all():
        raise ValueError("non-finite embedding values")
    index = {t: i for i, t in enumerate(toks)}
    return emb[torch.tensor([index[t] for t in tokens])]


# ----------------------------------------------------------------------------- scoring


def batches(order: list[int], lengths: list[int], budget: int, max_items: int):
    cur, width = [], 0
    for i in order:
        w = max(width, lengths[i])
        if cur and (w * (len(cur) + 1) > budget or len(cur) >= max_items):
            yield cur
            cur, w = [], lengths[i]
        cur.append(i)
        width = w
    if cur:
        yield cur


def pad(seqs, device):
    L = max(len(s) for s in seqs)
    ids = torch.zeros((len(seqs), L), dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, : len(s)] = torch.tensor(s)
        mask[b, : len(s)] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def score_domain(model, tok, domain: str, methods: dict[str, dict], device, budget: int, chunk: int):
    tokens = json.loads((DATA / f"{domain}_tokens.json").read_text(encoding="utf-8"))["tokens"]
    questions = json.loads((DATA / f"{domain}_questions.json").read_text(encoding="utf-8"))["questions"]
    embed = model.get_input_embeddings()
    hidden = embed.weight.shape[1]
    seg = Segmenter(tok, tokens, embed.weight.shape[0])
    letter_ids = []
    for k in LETTERS:
        ids = tok(" " + k, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, f"letter {k} is not a single token"
        letter_ids.append(ids[0])
    letter_ids = torch.tensor(letter_ids, device=device)
    gold = [LETTERS.index(q["answer"]) for q in questions]
    encs = [seg.encode(build_prompt(domain, q)) for q in questions]
    for e in encs:
        new_pos = [p for p, r in enumerate(e["rows"]) if r >= 0]
        e["kl_pos"] = list(range(new_pos[0], len(e["student"]))) if new_pos else [len(e["student"]) - 1]

    status, embs = {}, {}
    for key, paths in methods.items():
        if domain not in paths:
            status[key] = f"failed: no {domain}/new_embeddings.pt"
            continue
        try:
            embs[key] = load_artifact(paths[domain], tokens, hidden).to(device)
            status[key] = "ok"
        except Exception as exc:  # noqa: BLE001 - any artifact problem is a failed run
            status[key] = f"failed: {type(exc).__name__}: {exc}"[:300]

    n = len(questions)
    orig_pred = [0] * n
    pred = {k: [0] * n for k in embs}
    kl_q = {k: [0.0] * n for k in embs}
    kl_ans = {k: [0.0] * n for k in embs}
    lengths = [len(e["teacher"]) for e in encs]
    order = sorted(range(n), key=lambda i: -lengths[i])
    for idx in batches(order, lengths, budget, 64):
        t_ids, t_mask = pad([encs[i]["teacher"] for i in idx], device)
        s_ids, s_mask = pad([encs[i]["student"] for i in idx], device)
        rows, _ = pad([[r + 1 for r in encs[i]["rows"]] for i in idx], device)
        rows = rows - 1
        ht = model.model(input_ids=t_ids, attention_mask=t_mask, use_cache=False).last_hidden_state
        b_idx, s_pos, t_pos, q_of, last_flat = [], [], [], [], []
        for b, i in enumerate(idx):
            for p in encs[i]["kl_pos"]:
                b_idx.append(b); s_pos.append(p); t_pos.append(encs[i]["align"][p]); q_of.append(b)
            last_flat.append(len(q_of) - 1)
        b_idx = torch.tensor(b_idx, device=device); s_pos = torch.tensor(s_pos, device=device)
        t_pos = torch.tensor(t_pos, device=device); q_of_t = torch.tensor(q_of, device=device)
        last_flat = torch.tensor(last_flat, device=device)
        h_t = ht[b_idx, t_pos]
        last_t = torch.tensor([len(encs[i]["teacher"]) - 1 for i in idx], device=device)
        last_s = torch.tensor([len(encs[i]["student"]) - 1 for i in idx], device=device)
        ar = torch.arange(len(idx), device=device)
        t_letter = model.lm_head(ht[ar, last_t]).float()[:, letter_ids]
        for b, p in zip(idx, t_letter.argmax(-1).tolist()):
            orig_pred[b] = p
        safe = torch.where(rows >= 0, torch.zeros_like(s_ids), s_ids)
        base_in = embed(safe)
        is_new = (rows >= 0).unsqueeze(-1)
        for key in list(embs):
            x = torch.where(is_new, embs[key][rows.clamp_min(0)].to(base_in.dtype), base_in)
            hs = model.model(inputs_embeds=x, attention_mask=s_mask, use_cache=False).last_hidden_state
            h_s = hs[b_idx, s_pos]
            kl_pos = torch.empty(len(q_of), device=device, dtype=torch.float32)
            for c in range(0, len(q_of), chunk):
                lt = F.log_softmax(model.lm_head(h_t[c: c + chunk]).float(), dim=-1)
                ls = F.log_softmax(model.lm_head(h_s[c: c + chunk]).float(), dim=-1)
                kl_pos[c: c + chunk] = (lt.exp() * (lt - ls)).sum(-1)
            s_letter = model.lm_head(hs[ar, last_s]).float()[:, letter_ids]
            if not (torch.isfinite(kl_pos).all() and torch.isfinite(s_letter).all()):
                status[key] = "failed: non-finite model outputs"
                del embs[key]
                continue
            kl_pos = kl_pos.clamp_min(0.0)
            sums = torch.zeros(len(idx), device=device).index_add_(0, q_of_t, kl_pos)
            cnts = torch.zeros(len(idx), device=device).index_add_(0, q_of_t, torch.ones_like(kl_pos))
            per_q, at_ans, preds = (sums / cnts).tolist(), kl_pos[last_flat].tolist(), s_letter.argmax(-1).tolist()
            for b, i in enumerate(idx):
                pred[key][i], kl_q[key][i], kl_ans[key][i] = preds[b], per_q[b], at_ans[b]

    base_tokens = sum(len(e["teacher"]) for e in encs)
    new_tokens = sum(len(e["student"]) for e in encs)
    results, diagnostics = {}, {}
    for key in methods:
        diag = {"status": status[key], "question_count": n,
                "token_count_reduction_pct": 100.0 * (base_tokens - new_tokens) / base_tokens}
        if key in embs:
            acc = 100.0 * sum(int(pred[key][i] == gold[i]) for i in range(n)) / n
            kl = sum(kl_q[key]) / n
            match = 100.0 * sum(int(pred[key][i] == orig_pred[i]) for i in range(n)) / n
            if not (all(math.isfinite(v) for v in (acc, kl, match)) and 0.0 <= acc <= 100.0
                    and 0.0 <= match <= 100.0 and kl >= 0.0):
                diag["status"] = "failed: impossible metric value"
                results[key] = dict(WORST)
            else:
                results[key] = {"accuracy_pct": acc, "kl_to_original": min(kl, KL_CAP),
                                "answer_match_with_original_pct": match}
                diag["kl_at_answer_position"] = sum(kl_ans[key]) / n
        else:
            results[key] = dict(WORST)
        diagnostics[key] = diag
    original = {"accuracy_pct": 100.0 * sum(int(orig_pred[i] == gold[i]) for i in range(n)) / n, "kl_to_original": 0.0,
                "answer_match_with_original_pct": 100.0, "note": "original tokenization (no new tokens, no compression): upper bound, not a ranked method"}
    return results, diagnostics, original


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(WORKSPACE / "data/downloads/Qwen3-1.7B"))
    ap.add_argument("--checkpoint-root", default=str(WORKSPACE / "checkpoints"))
    ap.add_argument("--out", default=str(WORKSPACE / "scoring/scores_test.json"))
    ap.add_argument("--domains", default="biomedical,french")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--token-budget", type=int, default=6144)
    ap.add_argument("--vocab-chunk", type=int, default=1024)
    args = ap.parse_args()
    device = torch.device(args.device)
    root = Path(args.checkpoint_root)
    methods = discover(root)
    print(f"[{SLICE}] {len(methods)} method(s) under {root}: {sorted(methods)}", flush=True)

    model_dir, model_status = verified_model_dir(Path(args.model))
    print(f"[{SLICE}] base model check: {model_status}", flush=True)
    payload = {"_slice": SLICE, "_model_check": model_status, "experiments": {}}
    model = tok = None
    if model_dir is not None:
        tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, local_files_only=True).to(device)
        model.eval()
    for domain in args.domains.split(","):
        exp = DOMAINS[domain]["experiment"]
        if model is None:
            results = {k: dict(WORST) for k in methods}
            payload["experiments"][exp] = {"results": results,
                                           "_diagnostics": {k: {"status": f"failed: base model {model_status}"} for k in methods}}
            continue
        results, diagnostics, original = score_domain(model, tok, domain, methods, device, args.token_budget, args.vocab_chunk)
        payload["experiments"][exp] = {"results": results, "_diagnostics": diagnostics, "_original_tokenization": original}
        for k in sorted(results):
            print(f"[{SLICE}] {exp} {k}: {results[k]} {diagnostics[k]['status']}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"[{SLICE}] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
