# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

Token Distillation initializes embeddings for new tokenizer entries by matching a frozen language model's hidden states under the original subtokenization. The goal is to gain shorter tokenized sequences for domain terms without losing the behavior the model already had when reading those terms as multiple subtokens.

This workspace packages a scaled biomedical reproduction. It trains new input embeddings for Qwen3-1.7B on short biomedical contexts, compares against random, subtoken-mean, and next-token-prediction baselines, and evaluates held-out hidden-state fidelity plus token-count reduction.

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
# Problem Definition

Pretrained language models use a fixed tokenizer. Domain words that are not single tokens are split into multiple subtokens, which increases sequence length and can degrade behavior when a vocabulary is adapted after pretraining.

The task in this environment is to add biomedical whole-word tokens to a frozen causal language model and initialize their input embeddings. A method receives:

- a pretrained tokenizer and causal language model,
- a list of new biomedical token strings that are absent from the original vocabulary,
- short contexts containing those strings.

It must produce embedding vectors for the new tokens so that model behavior with the new single-token representation remains close to the original model behavior with the old multi-subtoken representation, while reducing token counts on contexts where the new terms occur.

The problem definition is method-agnostic: any approach may write compatible embedding artifacts under `checkpoints/<method>/new_embeddings.pt`, but evaluation must use the same held-out contexts and the same frozen base model.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
# Method

The paper proposes Token Distillation for initializing embeddings of newly added tokens.

For each new token string, the original tokenizer represents the string as multiple subtokens. Token Distillation keeps the pretrained transformer frozen and learns only the new input embedding rows. For a context containing a target token:

1. Run the original model on the original subtokenized sequence and save teacher hidden states.
2. Tokenize the same text with a tokenizer that includes the new token as a single token.
3. Inject the trainable new embedding at the new-token position while all original token embeddings and transformer weights remain frozen.
4. Optimize the new embedding to minimize mean squared error between teacher and student hidden states at aligned positions that occur after the target token.

The paper initializes Token Distillation from the mean of the original subtoken embeddings, uses AdamW without weight decay, and optimizes on retrieved contexts containing each target token. This reproduction implements that computation directly in `method/token_distill.py`. It also includes the paper's subtoken-mean, random, and next-token-prediction embedding baselines.

## Deviations

The paper's main biomedical experiments used 3B-8B models, about 2600 new tokens, PubMed retrieval, and downstream medical QA accuracy. This reproduction uses Qwen3-1.7B, 12 biomedical tokens, and a small tracked context set to fit the available budget. The algorithm is unchanged: only scale and data source are reduced.

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation

The reusable evaluator is `scripts/evaluate.sh`. It calls only code in `eval/` and reads embedding artifacts from `checkpoints/`; it does not import or rerun the paper method.

The scaled core benchmark is `biomedical_hidden_state_fidelity_qwen3_1_7b`:

- Base model: Qwen3-1.7B, used as a smaller member of the Qwen3 family evaluated in the paper.
- Data: held-out biomedical contexts in `data/biomedical_contexts.json`.
- Primary metric: mean squared error between hidden states from the original subtokenized sequence and hidden states from the new-token sequence at aligned post-token positions. Lower is better.
- Benefit metric: hidden-state cosine similarity. Higher is better.
- Constraint metrics: token-count reduction percentage and number of added tokens. These capture the paper's efficiency motivation and prevent improvements that discard compression.

The paper's large-scale reference protocol used 5-shot lm-evaluation-harness evaluation on Open Medical-LLM tasks and FrenchBench. Those paper numbers are recorded in `scoring/reference.json`; this environment uses a smaller hidden-state-fidelity benchmark so the actual Token Distillation objective can be evaluated within the available GPU budget.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
