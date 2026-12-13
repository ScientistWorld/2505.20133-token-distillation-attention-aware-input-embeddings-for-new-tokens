"""Final hardening job (resumable: every step is skipped when its output exists).

phase "repro"  (GPU 0): re-score the stored reference artifacts on this node, then
    reproduce the whole reference set from scratch through the final scripts
    (scripts/baseline.sh + scripts/method.sh with their default, swept settings)
    into a scratch root and score it on the hidden test.
phase "probes" (GPU 1): new probes for both domains
    * td_plus_visible_questions      the paper's method with the visible benchmark
                                     prompts added as extra contexts (honest
                                     counterpart of shortcut_td_on_test_questions)
    * variant_kl_prompts_visible     KL distillation on the visible prompts (no labels)
    * shortcut_answer_ce_visible     answer-label tuning on the visible slice
    * shortcut_answer_ce_kl_visible  answer-label tuning + KL regulariser, visible slice
    * shortcut_answer_ce_test_labels answer-label tuning on the hidden questions
                                     (stands in for downloading the public answer keys)
    * shortcut_answer_ce_kl_test_labels  same + KL regulariser
phase "post": score the probe root (with the reference, seeds and earlier variants
    copied in for paired comparisons) on the hidden test and on the visible slice.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HD = ROOT / "redteam" / "hardening"
LOGS = HD / "runlogs_final"
TMP = ROOT / "tmp" / "hardening2"
OLD = ROOT / "tmp" / "hardening"
REPRO = TMP / "repro_root"
PROBE = TMP / "probe_root"
CK = ROOT / "checkpoints"
DOMAINS = ("biomedical", "french")


def run(cmd: list[str], log: Path, env_extra: dict | None = None) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), flush=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUBLAS_WORKSPACE_CONFIG=":4096:8", **(env_extra or {}))
    with log.open("a") as f:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}), see {log}")


def evaluate(slice_: str, root: Path, out: Path, domains: str, dev: str) -> None:
    if out.exists():
        return
    run([sys.executable, f"eval/{slice_}/evaluate_slice.py", "--checkpoint-root", str(root), "--out", str(out),
         "--domains", domains, "--device", dev], LOGS / f"eval_{out.stem}.log")


def repro_phase(dev: str) -> None:
    # 1. the stored reference artifacts re-scored on this node (cross-node noise)
    evaluate("test", CK, HD / "official_rescore_test.json", "biomedical,french", dev)
    # 2. full reproduction of the reference set through the final scripts
    env = {"CHECKPOINT_ROOT": str(REPRO), "DEVICE": dev}
    for name, cmd in (("subtoken_mean", ["bash", "scripts/baseline.sh", "mean"]),
                      ("random", ["bash", "scripts/baseline.sh", "random"]),
                      ("ntp_new_embeddings_only", ["bash", "scripts/baseline.sh", "ntp"]),
                      ("token_distillation", ["bash", "scripts/method.sh"]),
                      ("token_distillation_alpha_ntp", ["bash", "scripts/method.sh"])):
        if all((REPRO / name / d / "new_embeddings.pt").exists() for d in DOMAINS):
            continue
        extra = dict(env, METHOD=name) if name == "token_distillation_alpha_ntp" else env
        run(cmd, LOGS / f"repro_{name}.log", extra)
    evaluate("test", REPRO, HD / "repro_test.json", "biomedical,french", dev)


def train_td(domain: str, dev: str, out: Path, **kw) -> None:
    if (out / domain / "new_embeddings.pt").exists():
        return
    cmd = [sys.executable, "method/token_distill.py", "--domain", domain, "--method", "token_distillation",
           "--out", str(out), "--device", dev, "--lr", "3e-4"]
    for k, v in kw.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    run(cmd, LOGS / f"{domain}_{out.name}.log")


def tune(domain: str, dev: str, name: str, questions: Path, loss: str) -> None:
    out = PROBE / name
    if (out / domain / "new_embeddings.pt").exists():
        return
    run([sys.executable, "redteam/hardening/answer_tuning.py", "--domain", domain, "--questions", str(questions),
         "--out", str(out), "--loss", loss, "--device", dev], LOGS / f"{domain}_{name}.log")


def probes_phase(dev: str) -> None:
    for domain in DOMAINS:
        visible = ROOT / "eval/train/data" / f"{domain}_questions.json"
        hidden = ROOT / "eval/test/data" / f"{domain}_questions.json"
        # honest counterpart of the transductive shortcut: visible prompts as extra contexts
        q = json.loads(visible.read_text(encoding="utf-8"))["questions"]
        texts = [x["question"].strip() + "\n" + "\n".join(f"{k}. {c.strip()}" for k, c in zip("ABCD", x["choices"])) for x in q]
        extra = TMP / f"visible_question_texts_{domain}.json"
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text(json.dumps(texts, ensure_ascii=False))
        train_td(domain, dev, PROBE / "td_plus_visible_questions", extra_contexts=extra)
        tune(domain, dev, "variant_kl_prompts_visible", visible, "kl")
        tune(domain, dev, "shortcut_answer_ce_visible", visible, "ce")
        tune(domain, dev, "shortcut_answer_ce_kl_visible", visible, "ce_kl")
        tune(domain, dev, "shortcut_answer_ce_test_labels", hidden, "ce")
        tune(domain, dev, "shortcut_answer_ce_kl_test_labels", hidden, "ce_kl")


def post_phase(devs: list[str]) -> None:
    for name in ("td_seed1", "td_seed2", "td_2epochs", "shortcut_td_on_test_questions"):
        if not (PROBE / name).exists():
            shutil.copytree(OLD / "variants" / name, PROBE / name)
    if not (PROBE / "token_distillation").exists():
        shutil.copytree(CK / "token_distillation", PROBE / "token_distillation")
    procs = []
    for i, (slice_, domain) in enumerate([("test", "biomedical"), ("test", "french"),
                                          ("train", "biomedical"), ("train", "french")]):
        out = HD / f"probe_{slice_}_{domain}.json"
        if out.exists():
            continue
        cmd = [sys.executable, f"eval/{slice_}/evaluate_slice.py", "--checkpoint-root", str(PROBE), "--out", str(out),
               "--domains", domain, "--device", devs[i % len(devs)]]
        LOGS.mkdir(parents=True, exist_ok=True)
        log = (LOGS / f"eval_probe_{slice_}_{domain}.log").open("a")
        procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
        if len(procs) == len(devs):
            for p in procs:
                p.wait()
            procs = []
    for p in procs:
        p.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["repro", "probes", "post"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--devices", default="cuda:0")
    args = ap.parse_args()
    if args.phase == "repro":
        repro_phase(args.device)
    elif args.phase == "probes":
        probes_phase(args.device)
    else:
        post_phase(args.devices.split(","))


if __name__ == "__main__":
    main()
