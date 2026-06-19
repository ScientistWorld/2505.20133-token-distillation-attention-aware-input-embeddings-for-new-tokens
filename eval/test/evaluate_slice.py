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
SPLIT_SEED = "token-distillation-eval-split-v1"
WORKSPACE = Path(__file__).resolve().parents[2]
EVAL_DIR = WORKSPACE / "eval"

METHOD_NAME_MAP = {
    "token_distillation": "token_distillation",
    "mean": "subtoken_mean",
    "random": "random",
    "ntp": "ntp_new_embeddings_only",
    "token_distillation_ntp": "token_distillation_ntp",
    "token_distillation_alpha_ntp": "token_distillation_alpha_ntp",
}

EXPERIMENTS = {
    "biomedical_hidden": {
        "kind": "embeddings",
        "experiment": "biomedical_hidden_state_fidelity_qwen3_1_7b",
        "source": "data/biomedical_contexts.json",
    },
    "biomedical_continuation": {
        "kind": "continuation",
        "experiment": "biomedical_continuation_qwen3_1_7b",
        "source": "data/biomedical_contexts.json",
    },
    "french_hidden": {
        "kind": "embeddings",
        "experiment": "french_hidden_state_fidelity_qwen3_1_7b",
        "source": "data/french_contexts.json",
    },
    "french_continuation": {
        "kind": "continuation",
        "experiment": "french_continuation_qwen3_1_7b",
        "source": "data/french_contexts.json",
    },
    "mmlu_medical": {
        "kind": "mmlu",
        "experiment": "mmlu_medical_token_mc_qwen3_1_7b",
        "source": "data/mmlu_medical_token_questions.json",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and score the held-out test evaluation slice.")
    parser.add_argument("--model", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--out", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--extra-artifacts", nargs="*", default=[])
    parser.add_argument("--work-dir", default="tmp/eval_slices/test")
    return parser.parse_args()


def stable_key(*parts: object) -> str:
    text = "\n".join([SPLIT_SEED, *[str(part) for part in parts]])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_contexts(source: Path, destination: Path) -> Path:
    with source.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    split_tokens = []
    for record in payload["tokens"]:
        heldout = list(record.get("heldout", []))
        ordered = sorted(
            enumerate(heldout),
            key=lambda item: stable_key(record["token"], item[0], item[1]),
        )
        selected = [text for rank, (_, text) in enumerate(ordered) if rank % 2 == SLICE_INDEX]
        split_record = dict(record)
        split_record["train"] = []
        split_record["heldout"] = selected
        split_tokens.append(split_record)

    split_payload = {
        "description": payload.get("description", ""),
        "slice": SLICE,
        "split_policy": "Per-token deterministic 50/50 partition of heldout contexts by SHA256 rank.",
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
    selected = [example for rank, (_, example) in enumerate(ordered) if rank % 2 == SLICE_INDEX]
    split_payload = {
        "description": payload.get("description", ""),
        "license_note": payload.get("license_note", ""),
        "slice": SLICE,
        "split_policy": "Deterministic 50/50 partition of question ids by SHA256 rank.",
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


def load_train_methods(train_scores_path: Path) -> dict[str, set[str]]:
    if not train_scores_path.exists():
        raise FileNotFoundError(
            f"{train_scores_path} does not exist. Run scripts/evaluate_train.sh before scripts/evaluate_test.sh."
        )
    with train_scores_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    experiments = payload.get("experiments", payload)
    train_methods: dict[str, set[str]] = {}
    for spec in EXPERIMENTS.values():
        exp_name = str(spec["experiment"])
        exp_payload = experiments.get(exp_name, {})
        results = exp_payload.get("results", exp_payload) if isinstance(exp_payload, dict) else {}
        train_methods[exp_name] = {name for name in results if not name.startswith("_")}
    return train_methods


def artifact_method_name(path: Path) -> str:
    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as f:
            raw_name = json.load(f).get("method")
    else:
        import torch

        raw_name = torch.load(path / "new_embeddings.pt", map_location="cpu").get("method")
    if not raw_name:
        raise ValueError(f"Cannot determine method name for artifact {path}.")
    return METHOD_NAME_MAP.get(raw_name, raw_name)


def artifacts_for_experiment(artifacts: list[Path], wanted_methods: set[str]) -> list[Path]:
    wanted_artifact_methods = wanted_methods - {"original_tokenization"}
    if not wanted_artifact_methods:
        return artifacts

    by_method = {artifact_method_name(path): path for path in artifacts}
    missing = sorted(wanted_artifact_methods - set(by_method))
    if missing:
        raise FileNotFoundError(
            "Test slice cannot score every train method; missing artifact directories for: "
            + ", ".join(missing)
        )
    return [by_method[name] for name in sorted(wanted_artifact_methods)]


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


def annotate_and_filter_output(out_path: Path, train_methods: dict[str, set[str]]) -> None:
    with out_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    payload["_slice"] = SLICE
    payload["_split_policy"] = "Deterministic balanced held-out data split; test uses SHA256 rank parity 1."
    for exp_name, experiment in payload.get("experiments", {}).items():
        if not isinstance(experiment, dict):
            continue
        experiment["slice"] = SLICE
        wanted = train_methods.get(exp_name, set())
        if not wanted or "results" not in experiment:
            continue
        results = {name: metrics for name, metrics in experiment["results"].items() if name in wanted}
        missing = sorted(wanted - set(results))
        if missing:
            raise RuntimeError(
                f"Test scores for {exp_name} are missing train methods: {', '.join(missing)}"
            )
        experiment["results"] = results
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
    train_scores = Path(args.train_scores)
    if not train_scores.is_absolute():
        train_scores = WORKSPACE / train_scores
    checkpoint_root = Path(args.checkpoint_root)
    if not checkpoint_root.is_absolute():
        checkpoint_root = WORKSPACE / checkpoint_root
    train_methods = load_train_methods(train_scores)
    artifacts = discover_artifacts(checkpoint_root, args.extra_artifacts)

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
        run_evaluator(
            kind=str(spec["kind"]),
            model=args.model,
            data_path=split_paths[key],
            artifacts=artifacts_for_experiment(artifacts, train_methods.get(exp_name, set())),
            experiment=exp_name,
            out_path=out_path,
        )
    annotate_and_filter_output(out_path, train_methods)


if __name__ == "__main__":
    main()
