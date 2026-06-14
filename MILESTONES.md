# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-14 03:30] - method_runs
- Implemented Token Distillation for added-token input embeddings: frozen causal LM, new tokenizer entries, trainable replacement rows, and hidden-state MSE against the original subtokenized teacher sequence.
- Added subtoken-mean, random, and next-token-prediction baselines that write the same embedding artifact format.

### [2026-06-14 03:45] - method_runs
- Completed scaled biomedical and French hidden-state-fidelity proxy benchmarks with Qwen3-1.7B.
- Token Distillation improved the direct distillation objective over random, subtoken-mean, and NTP baselines while preserving the same token-count reduction and added-token count.

### [2026-06-14 04:17] - method_runs
- Audited the existing workspace state, verified `python validate.py` and `python validate.py --compare` pass, and confirmed `eval/` does not import from `method/`.
- A parallel review found that hidden-state fidelity alone is not enough to claim the paper's downstream core claim.

### [2026-06-14 04:35] - method_runs
- Added a real MMLU medical multiple-choice subset containing the benchmark biomedical target terms.
- Added an evaluator for answer-letter likelihood using the learned embeddings in the prompt, so the next job can test a scaled downstream version of the paper's biomedical QA claim.

### [2026-06-14 04:31] - method_runs
- Fixed the downstream evaluator to score only answer continuations and prepared a targeted evaluation-only GPU job using existing biomedical checkpoints.
- Repeated `action: submit` states have not been consumed by the external runner; no downstream MMLU score artifact or job log exists yet, so `core_claim` is not claimed.

### [2026-06-14 04:50] - method_runs
- Audited continuation state and confirmed the implementation is a real Token Distillation reproduction, while the existing scores remain proxy-only.
- Added the pending MMLU downstream experiment to the scoring contract so the targeted GPU evaluation can write validated task-level scores.

## Stop Justification
- Not stopped. A downstream biomedical QA-style job is being submitted before any `core_claim` claim.
