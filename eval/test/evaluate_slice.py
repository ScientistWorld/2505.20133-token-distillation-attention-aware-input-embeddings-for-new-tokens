from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


SLICE = "test"
SLICE_INDEX = 1
SPLIT_SEED = "token-distillation-heldout-test-slice-v2"
WORKSPACE = Path(__file__).resolve().parents[2]
EVAL_DIR = WORKSPACE / "eval"

EXPERIMENTS = {
    "biomedical_hidden": {
        "kind": "embeddings",
        "experiment": "biomedical_hidden_state_fidelity_qwen3_1_7b",
        "source": "data/biomedical_contexts.json",
        "artifact_group": "biomedical",
    },
    "biomedical_continuation": {
        "kind": "continuation",
        "experiment": "biomedical_continuation_qwen3_1_7b",
        "source": "data/biomedical_contexts.json",
        "artifact_group": "biomedical",
    },
    "french_hidden": {
        "kind": "embeddings",
        "experiment": "french_hidden_state_fidelity_qwen3_1_7b",
        "source": "data/french_contexts.json",
        "artifact_group": "french",
    },
    "french_continuation": {
        "kind": "continuation",
        "experiment": "french_continuation_qwen3_1_7b",
        "source": "data/french_contexts.json",
        "artifact_group": "french",
    },
    "mmlu_medical": {
        "kind": "mmlu",
        "experiment": "mmlu_medical_token_mc_qwen3_1_7b",
        "source": "data/mmlu_medical_token_questions.json",
        "artifact_group": "biomedical",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and score the held-out test evaluation slice.")
    parser.add_argument("--model", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--out", default="scoring/scores_test.json")
    parser.add_argument("--extra-artifacts", nargs="*", default=[])
    parser.add_argument("--work-dir", default="tmp/eval_slices/test")
    return parser.parse_args()


def stable_key(*parts: object) -> str:
    text = "\n".join([SPLIT_SEED, *[str(part) for part in parts]])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_contexts(source: Path, destination: Path) -> Path:
    with source.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    all_contexts = []
    for record_idx, record in enumerate(payload["tokens"]):
        for heldout_idx, text in enumerate(record.get("heldout", [])):
            all_contexts.append((record_idx, heldout_idx, record["token"], text))
    ordered_contexts = sorted(
        all_contexts,
        key=lambda item: stable_key("context", item[2], item[1], item[3]),
    )
    excluded = {(ordered_contexts[SLICE_INDEX][0], ordered_contexts[SLICE_INDEX][1])} if ordered_contexts else set()

    split_tokens = []
    for record_idx, record in enumerate(payload["tokens"]):
        heldout = list(record.get("heldout", []))
        selected = [text for heldout_idx, text in enumerate(heldout) if (record_idx, heldout_idx) not in excluded]
        split_record = dict(record)
        split_record["train"] = []
        split_record["heldout"] = selected
        split_tokens.append(split_record)

    split_payload = {
        "description": payload.get("description", ""),
        "slice": SLICE,
        "split_policy": "Held-out deterministic leave-one-out sample of contexts.",
        "source_path": str(source),
        "tokens": split_tokens,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as f:
        json.dump(split_payload, f, indent=2)
    return destination


def split_questions(source: Path, destination: Path) -> Path:
    with source.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    examples = payload["examples"]
    ordered = sorted(
        enumerate(examples),
        key=lambda item: stable_key(item[1].get("id", item[0]), item[1].get("subject", ""), item[0]),
    )
    excluded_rank = SLICE_INDEX if ordered else -1
    selected = [example for rank, (_, example) in enumerate(ordered) if rank != excluded_rank]
    split_payload = {
        "description": payload.get("description", ""),
        "license_note": payload.get("license_note", ""),
        "slice": SLICE,
        "split_policy": "Held-out deterministic leave-one-out sample of question ids.",
        "source_path": str(source),
        "examples": selected,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as f:
        json.dump(split_payload, f, indent=2)
    return destination


def discover_artifacts(checkpoint_root: Path, extra_artifacts: list[str]) -> list[Path]:
    candidates: list[Path] = []
    if (checkpoint_root / "new_embeddings.pt").exists():
        candidates.append(checkpoint_root)
    if checkpoint_root.exists():
        candidates.extend(sorted(path for path in checkpoint_root.iterdir() if (path / "new_embeddings.pt").exists()))
    for raw_path in extra_artifacts:
        extra_path = Path(raw_path)
        candidates.append(extra_path if extra_path.is_absolute() else WORKSPACE / extra_path)

    artifacts: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        path = candidate.resolve()
        if path in seen or not (path / "new_embeddings.pt").exists():
            continue
        seen.add(path)
        artifacts.append(path)
    if not artifacts:
        raise FileNotFoundError(
            f"No artifact directories containing new_embeddings.pt found under {checkpoint_root}."
        )
    return artifacts


def artifacts_for_experiment(checkpoint_root: Path, group: str, extra_artifacts: list[str]) -> list[Path]:
    grouped_root = checkpoint_root / group
    if grouped_root.exists():
        try:
            return discover_artifacts(grouped_root, extra_artifacts)
        except FileNotFoundError:
            pass
    return discover_artifacts(checkpoint_root, extra_artifacts)


def run_evaluator(kind: str, model: str, data_path: Path, artifacts: list[Path], experiment: str, out_path: Path) -> None:
    if kind == "embeddings":
        script = EVAL_DIR / "evaluate_embeddings.py"
        data_flag = "--data"
    elif kind == "continuation":
        script = EVAL_DIR / "evaluate_continuation.py"
        data_flag = "--data"
    elif kind == "mmlu":
        script = EVAL_DIR / "evaluate_mmlu_choice.py"
        data_flag = "--questions"
    else:
        raise ValueError(f"Unknown evaluator kind: {kind}")

    cmd = [
        sys.executable,
        str(script),
        "--model",
        model,
        data_flag,
        str(data_path),
        "--artifacts",
        *[str(path) for path in artifacts],
        "--experiment",
        experiment,
        "--out",
        str(out_path),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{WORKSPACE}:{env.get('PYTHONPATH', '')}"
    subprocess.run(cmd, cwd=WORKSPACE, env=env, check=True)


def annotate_output(out_path: Path) -> None:
    with out_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    payload["_slice"] = SLICE
    payload["_split_policy"] = "Held-out deterministic leave-one-out sample for shortcut detection."
    for experiment in payload.get("experiments", {}).values():
        if not isinstance(experiment, dict):
            continue
        experiment["slice"] = SLICE
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir)
    if not work_dir.is_absolute():
        work_dir = WORKSPACE / work_dir
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = WORKSPACE / out_path
    checkpoint_root = Path(args.checkpoint_root)
    if not checkpoint_root.is_absolute():
        checkpoint_root = WORKSPACE / checkpoint_root

    split_paths = {
        "biomedical_hidden": split_contexts(WORKSPACE / str(EXPERIMENTS["biomedical_hidden"]["source"]), work_dir / "biomedical_contexts.json"),
        "biomedical_continuation": work_dir / "biomedical_contexts.json",
        "french_hidden": split_contexts(WORKSPACE / str(EXPERIMENTS["french_hidden"]["source"]), work_dir / "french_contexts.json"),
        "french_continuation": work_dir / "french_contexts.json",
        "mmlu_medical": split_questions(WORKSPACE / str(EXPERIMENTS["mmlu_medical"]["source"]), work_dir / "mmlu_medical_token_questions.json"),
    }

    if out_path.exists():
        out_path.unlink()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for key, spec in EXPERIMENTS.items():
        exp_name = str(spec["experiment"])
        artifacts = artifacts_for_experiment(checkpoint_root, str(spec["artifact_group"]), args.extra_artifacts)
        run_evaluator(
            kind=str(spec["kind"]),
            model=args.model,
            data_path=split_paths[key],
            artifacts=artifacts,
            experiment=exp_name,
            out_path=out_path,
        )
    annotate_output(out_path)


if __name__ == "__main__":
    main()
