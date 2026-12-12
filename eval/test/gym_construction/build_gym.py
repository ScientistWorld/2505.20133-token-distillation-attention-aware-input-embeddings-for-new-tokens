"""Build the gym's token lists, training-context pools and question splits.

Stdlib only. Follows the paper's token-selection recipe (Appendix C.1/C.2):
  * candidate tokens are whole words that occur in the evaluation benchmarks and
    are NOT a single token of the base vocabulary (we use the byte-level BPE
    form with a leading space, i.e. the word as it appears after a space);
  * words with digits / special characters are excluded (our word pattern only
    admits letters);
  * words occurring fewer than 5 times across the benchmarks are dropped;
  * words occurring in fewer than 25 documents of the reference corpus sample
    (PubMed for biomedical, fineweb-2 fra_Latn for French) are dropped.
The most frequent --max-tokens survivors (by benchmark frequency) are kept.

For every kept token, 25 snippets from distinct corpus documents are written to
the public training pool under data/ (the paper's budget: <= 25 snippets per
token, truncated to a small window around the token).

Benchmark questions that contain at least one new token are split
deterministically into a visible development slice (eval/train/data) and a
hidden test slice (eval/test/data).

Inputs are produced by fetch_sources.py and extract_pubmed.py (tmp/sources).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

WORD = re.compile(r"(?<= )([^\W\d_]+)")  # a maximal letter run preceded by a space
LETTERS = ("A", "B", "C", "D")
SALT = "token-distillation-gym-v3"


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


B2U = bytes_to_unicode()


def bpe_form(text: str) -> str:
    return "".join(B2U[b] for b in text.encode("utf-8"))


def h(*parts: object) -> str:
    return hashlib.sha256("\n".join([SALT, *map(str, parts)]).encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------
# Benchmarks -> uniform multiple-choice records


def load_rows(src: Path, name: str) -> list[dict]:
    return json.loads((src / f"{name}.json").read_text())["rows"]


def biomedical_questions(src: Path) -> list[dict]:
    out = []
    for i, r in enumerate(load_rows(src, "medmcqa_validation")):
        if r.get("choice_type") not in (None, "single", "multi"):
            continue
        out.append({"id": f"medmcqa/{r['id']}", "source": "medmcqa", "question": r["question"],
                    "choices": [r["opa"], r["opb"], r["opc"], r["opd"]], "answer": LETTERS[int(r["cop"])]})
    for i, r in enumerate(load_rows(src, "medqa_test")):
        opts = r["options"]
        ans = r.get("answer_idx")
        if ans is None:
            ans = next(k for k, v in opts.items() if v == r["answer"])
        out.append({"id": f"medqa/test/{i}", "source": "medqa", "question": r["question"],
                    "choices": [opts[k] for k in LETTERS], "answer": ans})
    for subject in ("anatomy", "clinical_knowledge", "college_biology", "college_medicine", "medical_genetics", "professional_medicine"):
        for i, r in enumerate(load_rows(src, f"mmlu_{subject}_test")):
            out.append({"id": f"mmlu/{subject}/test/{i}", "source": f"mmlu_{subject}", "question": r["question"],
                        "choices": list(r["choices"]), "answer": LETTERS[int(r["answer"])]})
    return [q for q in out if len(q["choices"]) == 4 and all(isinstance(c, str) and c.strip() for c in q["choices"])]


def french_questions(src: Path, hellaswag_max: int) -> list[dict]:
    out = []
    for split in ("train", "validation", "test"):
        for r in load_rows(src, f"fr_arc_challenge_{split}"):
            if len(r["choices"]) != 4:
                continue
            key = str(r["answerKey"]).strip()
            ans = LETTERS[int(key) - 1] if key.isdigit() else key
            if ans not in LETTERS:
                continue
            out.append({"id": f"fr_arc/{r['id']}", "source": "french_arc_challenge", "question": r["question"],
                        "choices": list(r["choices"]), "answer": ans})
    hs = load_rows(src, "fr_hellaswag_validation")
    hs = sorted(hs, key=lambda r: h("hellaswag", r["ind"], r["ctx"]))[:hellaswag_max]
    for r in hs:
        if len(r["endings"]) != 4 or str(r["label"]).strip() == "":
            continue
        ctx = r["ctx"].strip()
        out.append({"id": f"fr_hellaswag/{r['ind']}", "source": "french_hellaswag", "question": ctx,
                    "choices": list(r["endings"]), "answer": LETTERS[int(r["label"])]})
    for name, source in (("fr_grammar", "french_grammar"), ("fr_vocabulary", "french_vocabulary"), ("fr_reading", "french_reading")):
        for i, r in enumerate(load_rows(src, name)):
            q = r["question"]
            ctx = (r.get("context") or "").strip()
            if ctx and ctx != "No Context":
                q = f"{ctx}\n{q}"
            out.append({"id": f"{name}/{i}", "source": source, "question": q,
                        "choices": [r[f"answer{k}"] for k in LETTERS], "answer": str(r["answer"]).strip()})
    return [q for q in out if q["answer"] in LETTERS and all(isinstance(c, str) and c.strip() for c in q["choices"])]


# ----------------------------------------------------------------------------
# Prompt text (must match eval/train and eval/test prompt builders)


def nfc_question(q: dict) -> dict:
    q = dict(q)
    q["question"] = unicodedata.normalize("NFC", q["question"])
    q["choices"] = [unicodedata.normalize("NFC", c) for c in q["choices"]]
    return q


# Words of the evaluator's fixed prompt templates are never new tokens.
TEMPLATE_WORDS = set(WORD.findall(
    " The following is a multiple choice question about medicine. Answer with the letter of the correct option. Question: Answer:"
    " Voici une question à choix multiples. Répondez avec la lettre de la bonne option. Question : Réponse :"))


def question_text(q: dict) -> str:
    return q["question"].strip() + "\n" + "\n".join(f"{k}. {c.strip()}" for k, c in zip(LETTERS, q["choices"]))


# ----------------------------------------------------------------------------


def iter_corpus(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            yield d["id"], unicodedata.normalize("NFC", d["text"])


def snippet_window(text: str, start: int, end: int, before: int, after: int) -> str:
    lo = max(0, start - before)
    hi = min(len(text), end + after)
    if lo > 0:
        nxt = text.find(" ", lo)
        lo = nxt + 1 if 0 <= nxt < start - 1 else lo
    if hi < len(text):
        prv = text.rfind(" ", end, hi)
        hi = prv if prv > end else hi
    return text[lo:hi].strip()


def build_domain(name: str, questions: list[dict], corpus: Path, vocab: set[str], args, out_root: Path) -> None:
    # 1) benchmark word frequencies over the prompt text shown to the model
    bench = Counter()
    for q in questions:
        bench.update(WORD.findall(" " + question_text(q)))
    candidates = {w: c for w, c in bench.items()
                  if c >= args.min_bench_count and len(w) >= args.min_len and bpe_form(" " + w) not in vocab
                  and w not in TEMPLATE_WORDS}
    print(f"[{name}] {len(questions)} questions, {len(bench)} distinct words, {len(candidates)} multi-subtoken candidates", flush=True)

    # 2) corpus document frequency + snippets (first occurrence per document)
    docs = sorted(iter_corpus(corpus), key=lambda d: h(name, "doc", d[0]))
    doc_freq = Counter()
    snippets: dict[str, list[dict]] = defaultdict(list)
    for doc_id, text in docs:
        seen = set()
        padded = " " + text
        for m in WORD.finditer(padded):
            w = m.group(1)
            if w in candidates and w not in seen:
                seen.add(w)
                doc_freq[w] += 1
                if len(snippets[w]) < args.pool_size:
                    s, e = m.start(1) - 1, m.end(1) - 1  # offsets in the unpadded text
                    snippets[w].append({"doc": doc_id, "text": snippet_window(text, s, e, args.before_chars, args.after_chars)})
    kept = [w for w in candidates if doc_freq[w] >= args.min_corpus_docs]
    kept.sort(key=lambda w: (-candidates[w], w))
    kept = kept[: args.max_tokens]
    print(f"[{name}] {len(kept)} tokens kept (corpus docs >= {args.min_corpus_docs}); "
          f"benchmark freq range {candidates[kept[-1]]}..{candidates[kept[0]]}", flush=True)

    tokens = [" " + w for w in kept]
    kept_set = set(kept)

    # 3) training pool (public)
    pool = {
        "description": (
            f"Training-context pool for {len(tokens)} new {name} whole-word tokens. Each token string includes its "
            f"leading space (the form the word takes after a space). For every token, {args.pool_size} snippets from "
            f"distinct documents of the reference corpus ({'PubMed abstracts (ncbi/pubmed baseline)' if name == 'biomedical' else 'HuggingFaceFW/fineweb-2 fra_Latn'}) "
            f"contain the token as a whole word; snippets are short windows around the occurrence."
        ),
        "base_model": "Qwen/Qwen3-1.7B",
        "snippets_per_token": args.pool_size,
        "tokens": [{"token": t, "benchmark_count": candidates[t[1:]], "contexts": [s["text"] for s in snippets[t[1:]][: args.pool_size]]}
                   for t in tokens],
    }
    (args.data_dir / f"{name}_token_contexts.json").write_text(json.dumps(pool, ensure_ascii=False))

    # 4) questions with >= 1 new token, split visible / hidden
    affected = []
    for q in questions:
        words = set(WORD.findall(" " + question_text(q)))
        hits = sorted(words & kept_set)
        if hits:
            affected.append(q)
    affected.sort(key=lambda q: h(name, "split", q["id"]))
    n_visible = int(round(len(affected) * args.visible_fraction))
    visible, hidden = affected[:n_visible], affected[n_visible:]
    visible.sort(key=lambda q: q["id"])
    hidden.sort(key=lambda q: q["id"])
    print(f"[{name}] {len(affected)} questions contain a new token: {len(visible)} visible, {len(hidden)} hidden; "
          f"by source hidden={dict(Counter(q['source'] for q in hidden))}", flush=True)

    token_list = {"domain": name, "base_model": "Qwen/Qwen3-1.7B", "tokens": tokens}
    for split, qs, root in (("train", visible, args.train_dir), ("test", hidden, args.test_dir)):
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{name}_tokens.json").write_text(json.dumps(token_list, ensure_ascii=False, indent=1))
        (root / f"{name}_questions.json").write_text(json.dumps(
            {"domain": name, "slice": split, "questions": qs}, ensure_ascii=False, indent=1))
    (args.data_dir / f"{name}_tokens.json").write_text(json.dumps(token_list, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=Path, default=Path("tmp/sources"))
    ap.add_argument("--vocab", type=Path, default=Path("data/downloads/Qwen3-1.7B/vocab.json"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--train-dir", type=Path, default=Path("eval/train/data"))
    ap.add_argument("--test-dir", type=Path, default=Path("eval/test/data"))
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--min-bench-count", type=int, default=5)
    ap.add_argument("--min-corpus-docs", type=int, default=25)
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--pool-size", type=int, default=25)
    ap.add_argument("--before-chars", type=int, default=150)
    ap.add_argument("--after-chars", type=int, default=200)
    ap.add_argument("--visible-fraction", type=float, default=0.3)
    ap.add_argument("--hellaswag-max", type=int, default=3000)
    ap.add_argument("--domains", default="biomedical,french")
    args = ap.parse_args()
    vocab = set(json.loads(args.vocab.read_text()).keys())
    domains = args.domains.split(",")
    if "biomedical" in domains:
        build_domain("biomedical", [nfc_question(q) for q in biomedical_questions(args.sources)], args.sources / "pubmed_abstracts.jsonl", vocab, args, args.data_dir)
    if "french" in domains:
        build_domain("french", [nfc_question(q) for q in french_questions(args.sources, args.hellaswag_max)], args.sources / "fineweb2_fra_Latn.jsonl", vocab, args, args.data_dir)


if __name__ == "__main__":
    main()
