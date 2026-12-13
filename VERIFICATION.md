> **Superseded (hardening, Iteration 11).** This file describes the earlier 12-token gym (hidden-state, continuation and 12-question MMLU experiments). The current gym, its evaluator and its scores are described in `briefing/`, `scoring/` and `HARDENING.md`.

# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with completed scaled biomedical and French experiments, scored artifacts, train/test slices, and `action.yaml` already set to `done`. The claimed milestone remains justified: the implemented solution code is identifiable as the paper's actual added-token embedding procedure, and the compact scored experiments show behavior preservation plus token-count reduction against simple baselines.

## Issues Found

- Minor: Method-agnostic documentation in `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, and tracked data descriptions used wording that was too close to the reproduced method or paper-specific naming.
- Minor: Scored experiment weights made `biomedical_hidden_state_fidelity_qwen3_1_7b` slightly more important than the documented primary behavior experiment, `biomedical_continuation_qwen3_1_7b`.
- Minor: `scripts/evaluate.sh` defaulted to a fixed set of reproduced artifact directories, so a future method placed under `checkpoints/<method>/new_embeddings.pt` could be missed unless passed through `EXTRA_ARTIFACTS`.
- Cosmetic: A generated root-level `__pycache__/` directory was present.
- Cosmetic/infrastructure: `README.md` and `manifest.json` are read-only runtime mounts that can appear modified in broad git status checks; they are outside the research gym files and were not touched.

## Fixes Applied

- Reworded method-agnostic documentation and data descriptions to describe the task, evaluation, and artifacts without naming the reproduced method or exposing training-recipe details.
- Rebalanced `scoring/reference.json` weights so the biomedical continuation experiment is the largest scored reproduced experiment while preserving total experiment weight `1.0`.
- Kept the validated hidden-state primary metric as cosine similarity and aligned `scoring/TARGETS.md` with that contract.
- Updated `scripts/evaluate.sh` to discover every artifact directory containing `new_embeddings.pt` under `CHECKPOINT_ROOT`, while still accepting `EXTRA_ARTIFACTS`.
- Removed the generated root `__pycache__/`.
- Verified `scripts/download.sh` is self-contained, `shared/`-free, and has a paired real Hugging Face fetch for the local `data/downloads/Qwen3-1.7B` symlink. The checked URL resolves to HTTP 200 after redirect.
- Re-ran `python validate.py --compare`, `python validate.py --post-design`, shell syntax checks, Python bytecode compilation, eval/method separation checks, score key checks, and train/test slice marker checks.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use the implemented method, baselines, scripts, and scores. From-scratch agents can use the problem, data, constraints, and evaluation interface without importing from `method/`. The main limitation is scale: this is a compact Qwen3-1.7B gym with tracked local slices, not the full paper-scale biomedical QA, FrenchBench, and definition-generation suite.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled local benchmark rather than full paper-scale evaluation
