# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with completed scaled biomedical and French experiments, scored artifacts, train/test slices, and a final `action.yaml` already set to done. The claimed milestone is justified: the implemented method is the paper's actual added-token embedding optimization procedure, and the scored results show behavior preservation and token-count reduction against simple baselines on multiple compact settings.

## Issues Found

- Minor: `briefing/evaluation.md` was stale. It described only two reproduced experiments and referred to a future downstream job that has already completed.
- Minor: `scoring/DIRECTION.md` used wording that pointed too directly at the paper's method family. The file is method-safe rather than strictly method-agnostic, but the wording could still bias from-scratch agents.
- Minor: scaled gym-anchor experiments in `scoring/reference.json` were described as non-paper values but lacked explicit `notes` fields.
- Cosmetic/infrastructure: `README.md` and `manifest.json` are read-only devtmpfs mounts in this runtime, so they appear modified and cannot be restored from inside the container. This does not affect method code, evaluation, data, scoring, or scripts.

## Fixes Applied

- Updated `briefing/evaluation.md` to list all five reproduced experiments and remove the stale future-job text.
- Reworded `scoring/DIRECTION.md` and `scoring/EXPERIMENTS.md` to reduce method leakage in high-level guidance.
- Added explicit `notes` fields to scaled entries in `scoring/reference.json` clarifying which values are local gym anchors rather than published paper table values.
- Verified `scripts/download.sh` is `shared/`-free and that the Hugging Face model URL resolves to HTTP 200 after redirect.
- Verified `python validate.py --compare`, shell syntax, Python bytecode compilation, eval/method separation, train/test slice markers, and method-key alignment between `scores_train.json` and `scores_test.json`.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can reuse the implemented method, baselines, scripts, and scores; from-scratch agents can use the method-agnostic problem, data, and evaluation interface without importing from `method/`. The main limitation is scale: this is a compact Qwen3-1.7B gym with tracked context slices, not the paper's full biomedical QA, FrenchBench, and definition-generation suite.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled local benchmark rather than full paper-scale evaluation

## Final Turn Audit

- Re-ran `python validate.py --compare` and `python validate.py --post-design`; both passed.
- Rechecked shell syntax with `bash -n scripts/*.sh environment/setup.sh`; no syntax errors.
- Rechecked eval/data separation with `rg`; no `eval/` or `data/` imports from `method/`.
- Confirmed `data/downloads/Qwen3-1.7B` is a local symlink to the shared cache and `scripts/download.sh` includes the paired real Hugging Face fetch for fresh clones.
