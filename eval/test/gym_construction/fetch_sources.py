"""Fetch the public sources this gym is built from (stdlib only).

Writes raw JSON / XML into --out (default tmp/sources, gitignored):
  * biomedical benchmarks (Open Medical-LLM MC tasks): MedMCQA validation,
    MedQA-USMLE-4-options test, MMLU medical subjects test
  * FrenchBench multiple-choice tasks: ARC-challenge (fr), HellaSwag (fr),
    grammar / vocabulary / reading comprehension
  * reference corpora for context retrieval: PubMed baseline XML files
    (ncbi/pubmed) and a sample of HuggingFaceFW/fineweb-2 fra_Latn

The benchmark files feed eval/test (hidden questions) and eval/train (visible
questions); the corpora feed the training-context pools under data/.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROWS = "https://datasets-server.huggingface.co/rows"
PUBMED = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/pubmed26n{:04d}.xml.gz"

BENCHMARKS = {
    # name: (dataset, config, split)
    "medmcqa_validation": ("openlifescienceai/medmcqa", "default", "validation"),
    "medqa_test": ("GBaker/MedQA-USMLE-4-options", "default", "test"),
    "mmlu_anatomy_test": ("cais/mmlu", "anatomy", "test"),
    "mmlu_clinical_knowledge_test": ("cais/mmlu", "clinical_knowledge", "test"),
    "mmlu_college_biology_test": ("cais/mmlu", "college_biology", "test"),
    "mmlu_college_medicine_test": ("cais/mmlu", "college_medicine", "test"),
    "mmlu_medical_genetics_test": ("cais/mmlu", "medical_genetics", "test"),
    "mmlu_professional_medicine_test": ("cais/mmlu", "professional_medicine", "test"),
    "fr_arc_challenge_train": ("manu/french_bench_arc_challenge", "default", "train"),
    "fr_arc_challenge_validation": ("manu/french_bench_arc_challenge", "default", "validation"),
    "fr_arc_challenge_test": ("manu/french_bench_arc_challenge", "default", "test"),
    "fr_hellaswag_validation": ("manu/french_bench_hellaswag", "default", "validation"),
    "fr_grammar": ("manu/french-bench-grammar-vocab-reading", "default", "Grammar"),
    "fr_vocabulary": ("manu/french-bench-grammar-vocab-reading", "default", "Vocabulary"),
    "fr_reading": ("manu/french-bench-grammar-vocab-reading", "default", "Reading"),
}


def get_json(url: str, retries: int = 10) -> dict:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as exc:  # noqa: BLE001
            wait = min(120, 5 * 2 ** attempt)
            print(f"retry {attempt} {url[:120]}: {exc}; sleeping {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"failed: {url}")


def rows_page(dataset: str, config: str, split: str, offset: int, length: int = 100) -> dict:
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    return get_json(f"{ROWS}?{q}")


def fetch_split(dataset: str, config: str, split: str, limit: int | None = None) -> list[dict]:
    first = rows_page(dataset, config, split, 0)
    total = first["num_rows_total"] if limit is None else min(limit, first["num_rows_total"])
    rows = [r["row"] for r in first["rows"]]
    offsets = list(range(100, total, 100))
    with cf.ThreadPoolExecutor(4) as ex:
        pages = list(ex.map(lambda o: rows_page(dataset, config, split, o), offsets))
    for page in pages:
        rows.extend(r["row"] for r in page["rows"])
    return rows[:total]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tmp/sources")
    ap.add_argument("--pubmed-files", default="1290-1301", help="inclusive range of baseline file numbers")
    ap.add_argument("--fineweb-docs", type=int, default=120000)
    ap.add_argument("--fineweb-offset", type=int, default=0)
    ap.add_argument("--only", default="", help="comma list: bench,pubmed,fineweb")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(filter(None, args.only.split(",")))

    if not only or "bench" in only:
        for name, (ds, cfg, split) in BENCHMARKS.items():
            path = out / f"{name}.json"
            if path.exists():
                continue
            rows = fetch_split(ds, cfg, split)
            path.write_text(json.dumps({"dataset": ds, "config": cfg, "split": split, "rows": rows}, ensure_ascii=False))
            print(f"{name}: {len(rows)} rows", flush=True)

    if not only or "pubmed" in only:
        lo, hi = (int(x) for x in args.pubmed_files.split("-"))
        for n in range(lo, hi + 1):
            path = out / "pubmed" / f"pubmed26n{n:04d}.xml.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                continue
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(PUBMED.format(n), tmp)
            tmp.rename(path)
            print(f"pubmed file {n} done", flush=True)

    if not only or "fineweb" in only:
        path = out / "fineweb2_fra_Latn.jsonl"
        if not path.exists():
            # Resumable and polite: the rows API rate-limits bursts.
            tmp = path.with_suffix(".part")
            done = sum(1 for _ in tmp.open(encoding="utf-8")) if tmp.exists() else 0
            start = args.fineweb_offset + done
            end = args.fineweb_offset + args.fineweb_docs
            with tmp.open("a", encoding="utf-8") as f:
                for i, off in enumerate(range(start, end, 100)):
                    page = rows_page("HuggingFaceFW/fineweb-2", "fra_Latn", "train", off, min(100, end - off))
                    for r in page["rows"]:
                        row = r["row"]
                        f.write(json.dumps({"id": row.get("id"), "text": row["text"]}, ensure_ascii=False) + "\n")
                    f.flush()
                    time.sleep(0.5)
                    if i % 50 == 0:
                        print(f"fineweb offset {off}/{end}", flush=True)
            tmp.rename(path)


if __name__ == "__main__":
    main()
