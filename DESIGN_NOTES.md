> **Superseded (hardening, Iteration 11).** This file describes the earlier 12-token gym (hidden-state, continuation and 12-question MMLU experiments). The current gym, its evaluator and its scores are described in `briefing/`, `scoring/` and `HARDENING.md`.

# Train/Test Evaluation Design Notes

## What I Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side for copy-paste mistakes, output paths, slice paths, and hardcoded method defaults.
- Read `eval/train/evaluate_slice.py` and `eval/test/evaluate_slice.py` for cross-imports, method coupling, data split leakage, and whether scores are produced from method artifacts.
- Checked `scoring/reference.json` for forbidden paper-agreement metric shapes and required metric fields.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split scripts, parsed both split evaluators with `ast`, and ran `python validate.py --reference-only`.

## What I Changed

- Fixed a held-out execution trap in `scripts/evaluate_test.sh` and `eval/test/evaluate_slice.py`: test no longer requires `scoring/scores_train.json` or filters methods through train-slice results. It now discovers and scores method artifacts through the same checkpoint/extra-artifact interface as train.
- Reduced train-to-test leakage by changing train and test split salts and removing the visible train slice's explicit complement-style split descriptions.
- Strengthened the held-out slice with deterministic, mild test-only input shifts:
  - context experiments add short prefixes/suffixes while preserving the target token;
  - MMLU-style questions add short medical-scenario prefixes.
  These shifts are meant to catch methods that fit visible contexts too tightly while preserving the paper's vocabulary-adaptation task.
- Removed stale hardcoded method-name maps from the split wrappers.
- Added `description` fields to every metric entry in `scoring/reference.json`.

## Runtime Concerns for Next Iteration

- The test perturbations are intentionally modest but unrun. The runner should watch that `find_token_span` still succeeds for all perturbed contexts and that example/question counts remain comparable between train and test.
- Because the tracked source data remain visible, a future agent could still optimize against all raw contexts. The hidden perturbation layer should help, but stronger protection would require moving true held-out raw examples outside visible data in a later infrastructure pass.
- The two paper-table experiments in `reference.json` remain static reference anchors and are not emitted by `evaluate_train.sh` or `evaluate_test.sh`; the split scripts focus on the five runnable artifact-based experiments.
- I did not run model inference or compute any scores in this iteration, per the file-edit-only constraint.
