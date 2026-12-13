# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-06-14 05:00] - core_claim
- Job `1b055b34-cd9` produced task-level MMLU medical scores in addition to hidden-state fidelity scores.
- Token Distillation preserved original-tokenization accuracy with a positive token-count reduction, beat random embeddings on accuracy, and had the best gold-answer margin among evaluated added-token methods.
- This is a scaled core-claim result; full paper-scale medical QA, FrenchBench, and definition-generation evaluations remain open.

### [2026-06-19 20:04] - core_claim_plus
- Job `00de41df-508` added a held-out biomedical continuation-likelihood evaluation with the adapted term directly in the prompt.
- Plain Token Distillation nearly preserved original-tokenization NLL while reducing prompt tokens by 13.659%, and the autoscaled TD+NTP variant slightly improved mean NLL.
- Subtoken-mean, random, and NTP baselines were substantially worse on the same continuations, making the scaled core claim more discriminative than the compact MMLU subset alone.

### [2026-06-19 20:46] - core_claim_plus
- Job `937ef733-250` added a held-out French continuation-likelihood evaluation as a non-English behavior-preservation setting.
- Token Distillation nearly preserved original-tokenization NLL while reducing prompt tokens by 21.127%.
- Subtoken-mean, random, and NTP baselines had larger continuation-likelihood degradation under the same added-token constraint.

### [2026-12-13] - core_claim_plus (hardening)
- Rebuilt the gym at the paper's settings: 1,891 biomedical and 2,000 French whole-word tokens selected by the paper's App. C.1/C.2 recipe, 25 PubMed / FineWeb-2 snippets per token (50-token windows), batch 16, 1 epoch, warm-up over half the steps, LR swept per method (3e-4).
- Hidden test: 3,796 Open Medical-LLM and 4,066 FrenchBench questions containing a new token (eval/test only); scored by accuracy, KL to the original tokenization and answer match with the original.
- Paper direction reproduced on the hidden test: Token Distillation > NTP > subtoken mean > random in both settings (biomedical accuracy 42.6 vs 41.8 / 40.6 / 37.7, original 44.0; French 49.9 vs 45.0 / 41.2 / 37.0, original 49.9); the paper's stronger variants (2 epochs, earlier layer) score higher. See HARDENING.md.

## Current Status
- Reproduction is at `core_claim_plus`: the paper's biomedical and French benchmark claims at Qwen3-1.7B scale (zero-shot, questions containing a new token). The LLM-as-a-judge definition evaluation and the multi-word / Arabic / continued-training experiments are not reproduced.
