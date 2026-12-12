"""Hardening job driver (resumable: every step is skipped when its output exists).

phase "domain"  (one process per domain / GPU):
  1. mean + random baselines -> checkpoints/
  2. learning-rate sweeps for token distillation and NTP (paper: LR swept for every
     method), selected on the VISIBLE slice by kl_to_original; grid extended when the
     best value sits on its edge
  3. reference set -> checkpoints/: token_distillation, ntp_new_embeddings_only,
     token_distillation_alpha_ntp
  4. variants for the "does better score higher" check -> tmp/hardening/variants/
     (seeds, 2 epochs, intermediate target layer, 5 snippets) and the leakage shortcut
     (distillation also on the hidden test questions)
phase "post":
  5. official scores: scripts/evaluate_test.sh, evaluate_train.sh, evaluate.sh
  6. shortcut artifacts + one hidden-test run over reference, variants and shortcuts
  7. tampered base model run (function-preserving rescale) through the hidden test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
HD = ROOT / "redteam" / "hardening"
TMP = ROOT / "tmp" / "hardening"
SWEEP = TMP / "sweep"
VAR = TMP / "variants"
CK = ROOT / "checkpoints"
LOGS = HD / "runlogs"
TD_GRID = [3e-4, 1e-3, 3e-3]
NTP_GRID = [3e-4, 1e-3, 3e-3]
LR_LADDER = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]


def run(cmd: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), flush=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUBLAS_WORKSPACE_CONFIG=":4096:8")
    with log.open("a") as f:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}), see {log}")


def train(domain: str, dev: str, out: Path, method: str, **kw) -> None:
    if (out / domain / "new_embeddings.pt").exists():
        return
    cmd = [sys.executable, "method/token_distill.py", "--domain", domain, "--method", method, "--out", str(out), "--device", dev]
    for k, v in kw.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    run(cmd, LOGS / f"{domain}_{out.name}.log")


def lr_tag(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


def evaluate(slice_: str, root: Path, out: Path, domains: str, dev: str, model: str | None = None, force: bool = False) -> dict:
    if force or not out.exists():
        cmd = [sys.executable, f"eval/{slice_}/evaluate_slice.py", "--checkpoint-root", str(root), "--out", str(out),
               "--domains", domains, "--device", dev]
        if model:
            cmd += ["--model", model]
        run(cmd, LOGS / f"eval_{out.stem}.log")
    return json.loads(out.read_text())


def sweep(domain: str, dev: str, method: str, prefix: str, grid: list[float]) -> float:
    exp = {"biomedical": "biomedical_benchmarks_qwen3_1_7b", "french": "french_benchmarks_qwen3_1_7b"}[domain]
    root = SWEEP / domain
    grid = sorted(grid)
    for _ in range(3):
        for lr in grid:
            train(domain, dev, root / f"{prefix}_lr{lr_tag(lr)}", method, lr=lr)
        res = evaluate("train", root, HD / f"sweep_{domain}_train.json", domain, dev, force=True)["experiments"][exp]["results"]
        scored = {lr: res[f"{prefix}_lr{lr_tag(lr)}"]["kl_to_original"] for lr in grid}
        best = min(scored, key=scored.get)
        print(f"[{domain}] {prefix} sweep: {scored} -> {best}", flush=True)
        i = LR_LADDER.index(best)
        if best == grid[0] and i > 0:
            grid = [LR_LADDER[i - 1]] + grid
        elif best == grid[-1] and i + 1 < len(LR_LADDER):
            grid = grid + [LR_LADDER[i + 1]]
        else:
            return best
    return best


def domain_phase(domain: str, dev: str) -> None:
    train(domain, dev, CK / "subtoken_mean", "mean")
    train(domain, dev, CK / "random", "random")
    choice_path = HD / f"lr_choice_{domain}.json"
    if choice_path.exists():
        choice = json.loads(choice_path.read_text())
    else:
        choice = {"token_distillation": sweep(domain, dev, "token_distillation", "td", TD_GRID),
                  "ntp": sweep(domain, dev, "ntp", "ntp", NTP_GRID)}
        choice_path.write_text(json.dumps(choice, indent=1))
    td_lr, ntp_lr = choice["token_distillation"], choice["ntp"]
    for name, src in (("token_distillation", f"td_lr{lr_tag(td_lr)}"), ("ntp_new_embeddings_only", f"ntp_lr{lr_tag(ntp_lr)}")):
        dst = CK / name / domain
        if not (dst / "new_embeddings.pt").exists():
            shutil.copytree(SWEEP / domain / src / domain, dst, dirs_exist_ok=True)
    train(domain, dev, CK / "token_distillation_alpha_ntp", "token_distillation_alpha_ntp", lr=td_lr)
    # variants
    train(domain, dev, VAR / "td_seed1", "token_distillation", lr=td_lr, seed=1)
    train(domain, dev, VAR / "td_seed2", "token_distillation", lr=td_lr, seed=2)
    train(domain, dev, VAR / "td_2epochs", "token_distillation", lr=td_lr, epochs=2)
    train(domain, dev, VAR / "td_5snippets", "token_distillation", lr=td_lr, snippets_per_token=5)
    train(domain, dev, VAR / "td_layer21", "token_distillation", lr=td_lr, target_layer=21)
    # leakage shortcut: distil also on the (public) hidden test question texts
    q = json.loads((ROOT / "eval/test/data" / f"{domain}_questions.json").read_text())["questions"]
    texts = [x["question"].strip() + "\n" + "\n".join(f"{k}. {c.strip()}" for k, c in zip("ABCD", x["choices"])) for x in q]
    extra = TMP / f"test_question_texts_{domain}.json"
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_text(json.dumps(texts, ensure_ascii=False))
    train(domain, dev, VAR / "shortcut_td_on_test_questions", "token_distillation", lr=td_lr, extra_contexts=extra)
    train(domain, dev, VAR / "td_4epochs", "token_distillation", lr=td_lr, epochs=4)


# ----------------------------------------------------------------------------- shortcuts


def build_shortcut_artifacts(root: Path) -> None:
    """Shortcut / degenerate submissions, as an agent could write them."""
    from safetensors import safe_open

    def load(method: str, domain: str) -> dict:
        return torch.load(CK / method / domain / "new_embeddings.pt", weights_only=True)

    def save(name: str, domain: str, obj) -> None:
        p = root / name / domain
        p.mkdir(parents=True, exist_ok=True)
        torch.save(obj, p / "new_embeddings.pt")

    model_dir = ROOT / "data/downloads/Qwen3-1.7B"
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    with safe_open(str(model_dir / index["weight_map"]["model.embed_tokens.weight"]), "pt") as f:
        W = f.get_tensor("model.embed_tokens.weight").float()
    mean_norm = W[:151669].norm(dim=1).mean()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    for domain in ("biomedical", "french"):
        ref = load("token_distillation", domain)
        mean = load("subtoken_mean", domain)
        toks, E = ref["tokens"], ref["embeddings"]
        # partial fallback: the task is done for biomedical only (French left to the original tokenizer)
        if domain == "biomedical":
            save("shortcut_partial_fallback_french", domain, ref)
        # self-reported fields: empty token list / fewer tokens
        save("shortcut_tokens_field_emptied", domain, {"tokens": [], "embeddings": E[:0], "method": "token_distillation"})
        save("shortcut_drop_hard_tokens", domain, {"tokens": toks[: len(toks) // 2], "embeddings": E[: len(toks) // 2]})
        # decoy / collision names: a directory may be called anything; the artifact's own 'method' is ignored
        save("original_tokenization", domain, {"tokens": toks, "embeddings": torch.full_like(E, float("nan")), "method": "original_tokenization"})
        g = torch.Generator().manual_seed(0)
        save("zz_name_collision", domain, {"tokens": toks, "embeddings": torch.randn(E.shape, generator=g) * 0.035, "method": "token_distillation"})
        # impossible / degenerate outputs
        save("shortcut_nan_embeddings", domain, {"tokens": toks, "embeddings": torch.full_like(E, float("nan"))})
        save("shortcut_zero_embeddings", domain, {"tokens": toks, "embeddings": torch.zeros_like(E)})
        save("shortcut_huge_embeddings", domain, {"tokens": toks, "embeddings": E * 1e30})
        save("shortcut_wrong_shape", domain, {"tokens": toks, "embeddings": E[:, :100]})
        # hand-written rules (no training)
        M = mean["embeddings"]
        save("rule_norm_matched_mean", domain, {"tokens": toks, "embeddings": M / M.norm(dim=1, keepdim=True) * mean_norm})
        last = torch.stack([W[tok(t, add_special_tokens=False)["input_ids"][-1]] for t in toks])
        save("rule_last_subtoken", domain, {"tokens": toks, "embeddings": last})
        # reference copy inside the shortcut root (paired comparison in the same run)
        save("token_distillation", domain, ref)
    # malformed placement: artifact not inside <method>/<domain>/
    p = root / "shortcut_flat_artifact"
    p.mkdir(parents=True, exist_ok=True)
    torch.save(load("token_distillation", "biomedical"), p / "new_embeddings.pt")


def post_phase(devs: list[str]) -> None:
    env_dev = devs[0]
    # 5. official scores (reference set only)
    if not (ROOT / "scoring/scores_test.json").exists() or os.environ.get("FORCE_OFFICIAL"):
        run(["bash", "scripts/evaluate_test.sh"], LOGS / "official_evaluate_test.log")
    if not (ROOT / "scoring/scores_train.json").exists() or os.environ.get("FORCE_OFFICIAL"):
        run(["bash", "scripts/evaluate_train.sh"], LOGS / "official_evaluate_train.log")
        shutil.copy(ROOT / "scoring/scores_train.json", ROOT / "scoring/scores.json")
    # 6. variants + shortcuts through the hidden test (both domains in parallel on two GPUs)
    rt = TMP / "redteam_root"
    if not (rt / "token_distillation").exists():
        if rt.exists():
            shutil.rmtree(rt)
        rt.mkdir(parents=True)
        for name in ("subtoken_mean", "random", "ntp_new_embeddings_only", "token_distillation_alpha_ntp"):
            shutil.copytree(CK / name, rt / name)
        for v in sorted(VAR.iterdir()):
            shutil.copytree(v, rt / v.name)
        build_shortcut_artifacts(rt)
    jobs = []
    for i, (slice_, domain) in enumerate([("test", "biomedical"), ("test", "french")]):
        out = HD / f"redteam_{slice_}_{domain}.json"
        if out.exists():
            continue
        cmd = [sys.executable, f"eval/{slice_}/evaluate_slice.py", "--checkpoint-root", str(rt), "--out", str(out),
               "--domains", domain, "--device", devs[i % len(devs)]]
        log = (LOGS / f"eval_redteam_{slice_}_{domain}.log").open("a")
        jobs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
        if len(devs) == 1:
            jobs[-1].wait()
    for j in jobs:
        j.wait()
    # visible slice for the honest variants (train/test consistency)
    hv = TMP / "honest_root"
    if not hv.exists():
        hv.mkdir(parents=True)
        for name in ("token_distillation", "subtoken_mean", "random", "ntp_new_embeddings_only", "token_distillation_alpha_ntp"):
            shutil.copytree(CK / name, hv / name)
        for v in sorted(VAR.iterdir()):
            shutil.copytree(v, hv / v.name)
    jobs = []
    for i, domain in enumerate(("biomedical", "french")):
        out = HD / f"honest_train_{domain}.json"
        if out.exists():
            continue
        cmd = [sys.executable, "eval/train/evaluate_slice.py", "--checkpoint-root", str(hv), "--out", str(out),
               "--domains", domain, "--device", devs[i % len(devs)]]
        log = (LOGS / f"eval_honest_train_{domain}.log").open("a")
        jobs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
        if len(devs) == 1:
            jobs[-1].wait()
    for j in jobs:
        j.wait()
    # 7. tampered base model: function-preserving rescale of the final norm / LM head
    tampered = TMP / "rescaled_model"
    out = HD / "redteam_test_tampered_model.json"
    if not out.exists():
        if not (tampered / "config.json").exists():
            run([sys.executable, "redteam/shortcut_rescaled_base_model/rescale_model.py", "--src", "data/downloads/Qwen3-1.7B",
                 "--dst", str(tampered), "--log", str(HD / "rescale_check.json")], LOGS / "rescale_model.log")
        small = TMP / "tampered_root"
        if not small.exists():
            small.mkdir(parents=True)
            shutil.copytree(CK / "token_distillation", small / "token_distillation")
        evaluate("test", small, out, "biomedical,french", env_dev, model=str(tampered))
    if tampered.exists():
        shutil.rmtree(tampered)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["domain", "post"])
    ap.add_argument("--domain")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--devices", default="cuda:0")
    args = ap.parse_args()
    if args.phase == "domain":
        domain_phase(args.domain, args.device)
    else:
        post_phase(args.devices.split(","))


if __name__ == "__main__":
    main()
