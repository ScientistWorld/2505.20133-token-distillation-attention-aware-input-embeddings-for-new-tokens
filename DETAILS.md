# Overview

**Paper ID:** 2505.20133

**Title:** Token Distillation: Attention-Aware Input Embeddings for New Tokens

**Domain:** Language model tokenizer and vocabulary adaptation

Token Distillation initializes embeddings for new tokenizer entries by matching a frozen language model's hidden states under the original subtokenization. The goal is to gain shorter tokenized sequences for domain or language terms without losing the behavior the model already had when reading those terms as multiple subtokens.

This workspace packages a scaled biomedical and French reproduction. It trains new input embeddings for Qwen3-1.7B on short contexts, compares against random, subtoken-mean, and next-token-prediction baselines, and evaluates held-out hidden-state fidelity plus token-count reduction.

---

# Problem Definition

Pretrained language models use fixed tokenizers. Domain-specific or language-specific words that are missing from the original vocabulary are split into multiple subtokens, which increases sequence length and can degrade model behavior after vocabulary adaptation.

The task in this environment is to add new whole-word tokens to a frozen causal language model and initialize their input embeddings. A valid submission receives a pretrained tokenizer and model, a fixed list of new token strings, and short contexts containing those strings. It must produce embedding vectors for the new tokens so that model behavior with the new single-token representation remains close to the original model behavior with the old multi-subtoken representation, while reducing token counts on contexts where the new terms occur.

The problem definition is method-agnostic: any approach may write compatible embedding artifacts under `checkpoints/<method>/new_embeddings.pt`, but evaluation must use the same held-out contexts and frozen base model.

---

# Method

The paper proposes Token Distillation for initializing embeddings of newly added tokens.

For each new token string, the original tokenizer represents the string as multiple subtokens. Token Distillation keeps the pretrained transformer frozen and learns only the new input embedding rows. For a context containing a target token:

1. Run the original model on the original subtokenized sequence and save teacher hidden states.
2. Tokenize the same text with a tokenizer that includes the new token as a single token.
3. Inject the trainable new embedding at the new-token position while all original token embeddings and transformer weights remain frozen.
4. Optimize the new embedding to minimize mean squared error between teacher and student hidden states at aligned positions after the target token.

The paper initializes Token Distillation from the mean of the original subtoken embeddings, uses AdamW without weight decay, and optimizes on retrieved contexts containing each target token. This reproduction implements that computation directly in `method/token_distill.py`. It also includes the paper's subtoken-mean, random, and next-token-prediction embedding baselines.

## Deviations

The paper's main biomedical experiments used 3B-8B models, about 2,600 new tokens, PubMed retrieval, and downstream medical QA accuracy. This reproduction uses Qwen3-1.7B, 12 biomedical tokens, 12 French tokens, and small tracked context sets to fit the available budget. The algorithm is unchanged; only scale and data source are reduced.

---

# Evaluation

The reusable evaluator is `scripts/evaluate.sh`. It calls only code in `eval/` and reads submitted artifacts from `checkpoints/`; it does not import or rerun any solution code.

The scaled benchmark includes five reproduced experiments:

- `biomedical_hidden_state_fidelity_qwen3_1_7b`
- `french_hidden_state_fidelity_qwen3_1_7b`
- `biomedical_continuation_qwen3_1_7b`
- `french_continuation_qwen3_1_7b`
- `mmlu_medical_token_mc_qwen3_1_7b`

These experiments use Qwen3-1.7B as a fixed base model. Held-out contexts live in `data/biomedical_contexts.json`, `data/french_contexts.json`, and `data/mmlu_medical_token_questions.json`.

The model-state fidelity experiments score whether compact tokenized inputs keep the frozen model's internal activations close to the original tokenizer's activations on held-out contexts. The continuation experiments score held-out continuation likelihood after target terms appear in the prompt. The downstream multiple-choice experiment scores answer accuracy and answer likelihood on a compact medical question set.

Constraint metrics include token-count reduction percentage, the number of added tokens, and behavior gaps from original tokenization. These capture the efficiency motivation and prevent improvements that simply fall back to the original tokenizer or add more vocabulary entries.

The original large-scale reference protocol used 5-shot `lm-evaluation-harness` evaluation on Open Medical-LLM tasks and FrenchBench. Those published numbers are recorded in `scoring/reference.json`; this environment uses smaller tracked data slices so vocabulary-adaptation behavior can be evaluated within the available GPU budget.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 27m | **GPU**: 0.3h
- **Jobs**: 5 total (2 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (2 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 58m | **GPU**: 0.1h
- **Jobs**: 7 total (4 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 31m | **GPU**: 0.1h
- **Jobs**: 7 total (4 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 31m | **GPU**: 0.1h
- **Jobs**: 7 total (4 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.2h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.1h
- **Jobs**: 10 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 10 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 10 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 10 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 17m | **GPU**: 1.8h
- **Jobs**: 12 total (9 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
