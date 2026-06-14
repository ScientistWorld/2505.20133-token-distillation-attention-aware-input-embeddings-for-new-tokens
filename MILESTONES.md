# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-14 03:30] - method_runs
- Implemented Token Distillation with frozen transformer weights, added tokenizer entries, trainable new input embeddings, and hidden-state MSE against original-tokenization teacher states.
- Added random, subtoken-mean, and next-token-prediction baselines.

### [2026-06-14 04:40] - core_claim
- Completed the scaled biomedical benchmark.
- Token Distillation improved held-out hidden-state MSE and cosine similarity over all implemented baselines while preserving the same token-count reduction and added-token count.

### [2026-06-14 05:10] - core_claim_plus
- Completed an additional scaled French benchmark with the same evaluation protocol.
- Token Distillation again improved held-out hidden-state fidelity over random, subtoken-mean, and next-token-prediction baselines.

### [2026-06-14 06:00] - core_claim_plus
- Continuation audit confirmed the method implementation is the paper's hidden-state Token Distillation algorithm, not a surrogate.
- Fixed scoring descriptions to label scaled hidden-state reference values as gym anchors from completed jobs rather than paper-reported metrics.
- Re-ran `python validate.py --compare`; all structural checks pass.

## Stop Justification
- Completed at milestone `core_claim_plus`; full paper-scale downstream QA and FrenchBench evaluation would require substantially larger model, token, and dataset scale.
