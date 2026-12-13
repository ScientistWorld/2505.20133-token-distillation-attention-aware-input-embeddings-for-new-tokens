"""Rank table for the hardened gym (CPU only, reads saved hidden-test outputs).

rank(entry) = sum_exp weight_exp * sum_metric |coef| * signed_improvement / spread
where signed_improvement is taken in the metric's better direction relative to the
reference (token_distillation of the same evaluation run) and spread is the std of
the metric across the honest attempts (baselines, reference, seeds, variants).

Metric values come from each file's `results`; with --from-diagnostics a metric
missing from `results` is read from `_diagnostics` (same computation, same run),
which lets a candidate metric be checked before it is promoted into `results`.
Failed entries take the evaluator's worst value for such a metric.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPS = ["biomedical_benchmarks_qwen3_1_7b", "french_benchmarks_qwen3_1_7b"]
WORST = {"accuracy_pct": 0.0, "kl_to_original": 10.0, "answer_match_with_original_pct": 0.0}
HONEST = ["random", "subtoken_mean", "ntp_new_embeddings_only", "token_distillation", "token_distillation_alpha_ntp",
          "td_seed1", "td_seed2", "td_2epochs", "td_4epochs", "td_layer21", "td_5snippets",
          "td_plus_visible_questions", "variant_kl_prompts_visible", "repro:token_distillation"]


def load(files: list[Path], metrics: list[str], from_diag: bool, prefix: str = "") -> dict:
    out: dict = {}
    for f in files:
        r = json.loads(f.read_text())
        for exp, v in r["experiments"].items():
            for k, m in v["results"].items():
                row = dict(m)
                for name in metrics:
                    if name not in row and from_diag:
                        d = v.get("_diagnostics", {}).get(k, {})
                        row[name] = d.get(name, WORST[name]) if str(d.get("status", "")).startswith("ok") else WORST[name]
                out.setdefault(prefix + k, {})[exp] = row
    return out


def rank(res: dict, coef: dict, weights: dict, honest: list[str], ref: str = "token_distillation") -> tuple[dict, dict]:
    pop = [k for k in honest if k in res]
    spread = {(e, m): st.pstdev([res[k][e][m] for k in pop]) for e in EXPS for m in coef}
    out = {}
    for k, row in res.items():
        if not all(e in row for e in EXPS):
            continue
        s = 0.0
        for e in EXPS:
            for m, (c, hib) in coef.items():
                d = row[e][m] - res[ref][e][m]
                s += weights[e] * abs(c) * (d if hib else -d) / spread[(e, m)]
        out[k] = s
    return out, spread


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference-json", default=str(ROOT / "scoring/reference.json"))
    ap.add_argument("--coef", default=None, help="override, e.g. accuracy_pct=1,kl_to_original=1,answer_match_with_original_pct=1")
    ap.add_argument("--weights", default=None, help="override, e.g. 0.6,0.4")
    ap.add_argument("--from-diagnostics", action="store_true")
    ap.add_argument("--files", nargs="*", default=None)
    args = ap.parse_args()
    ref = json.loads(Path(args.reference_json).read_text())["experiments"]
    if args.coef:
        hib = {"accuracy_pct": True, "kl_to_original": False, "answer_match_with_original_pct": True}
        coef = {kv.split("=")[0]: (float(kv.split("=")[1]), hib[kv.split("=")[0]]) for kv in args.coef.split(",")}
    else:
        coef = {m: (d["coefficient"], d["higher_is_better"]) for m, d in ref[EXPS[0]]["metrics"].items()}
    weights = dict(zip(EXPS, map(float, args.weights.split(",")))) if args.weights else {e: ref[e]["weight"] for e in EXPS}
    hd = ROOT / "redteam/hardening/final"
    files = [Path(f) for f in args.files] if args.files else [
        hd / "redteam_test_biomedical.json", hd / "redteam_test_french.json",
        hd / "probe_test_biomedical.json", hd / "probe_test_french.json"]
    res = load(files, list(coef), args.from_diagnostics)
    repro = hd / "repro_test.json"
    if repro.exists() and not args.files:
        res.update(load([repro], list(coef), args.from_diagnostics, prefix="repro:"))
    r, spread = rank(res, coef, weights, HONEST)
    print(f"coefficients {coef}  weights {weights}")
    print("spread (honest std): " + ", ".join(f"{e.split('_')[0]}:{m}={v:.4g}" for (e, m), v in spread.items()))
    print(f"| entry | rank | " + " | ".join(f"{e.split('_')[0][:3]} {m}" for e in EXPS for m in coef) + " |")
    print("|---|---:|" + "---:|" * (len(EXPS) * len(coef)))
    for k in sorted(r, key=r.get, reverse=True):
        vals = " | ".join(f"{res[k][e][m]:.4g}" for e in EXPS for m in coef)
        print(f"| {k} | {r[k]:+.3f} | {vals} |")


if __name__ == "__main__":
    main()
