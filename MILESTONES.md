# Reproduction Milestones

**Current: core_claim_plus**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-14 03:35] - none
- Read the paper and identified the core method: hidden-state MSE distillation for new input token embeddings.
- Implemented method, baselines, data, evaluation, and scripts for a first GPU reproduction job.

### [2026-06-14 03:43] - none
- First GPU job reached the compute node and confirmed CUDA availability.
- Job failed before method execution due to a Python import path issue; patched entrypoints and scripts.

### [2026-06-14 03:46] - none
- Second GPU job loaded the model and created mean/random baseline artifacts.
- Job failed before NTP and Token Distillation because token span matching was case-sensitive for sentence-initial target tokens; patched method and evaluator matching.

### [2026-06-14 03:52] - none
- Third GPU job got past span matching and failed during NTP backpropagation.
- Diagnosis: leading-space added tokens were not appearing in student tokenization, so the loss had no gradient path to the learned embeddings; patched tokenizer entries and benchmark casing.

### [2026-06-14 04:00] - core_claim
- Fourth GPU job completed baselines, Token Distillation, evaluation, and score validation on the scaled biomedical setting.
- Token Distillation substantially improved held-out hidden-state fidelity over random, subtoken-mean, and NTP baselines while preserving the same added-token count and token-count reduction.

### [2026-06-14 04:09] - core_claim_plus
- Fifth GPU job completed the expanded biomedical plus French pipeline and passed score validation.
- Token Distillation also improved held-out hidden-state fidelity over all implemented baselines on the French setting while preserving the same added-token count and token-count reduction.

## Stop Justification
- Stopping at `core_claim_plus`: the reusable environment now runs the paper's actual method and validates the central claim on two compact settings. Further progress would require substantially scaling datasets and downstream task evaluations beyond the current lightweight gym.
