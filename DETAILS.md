# Overview

**Paper ID:** 2505.20133

**Title:** Token Distillation: Attention-Aware Input Embeddings for New Tokens

**Domain:** Language-model vocabulary adaptation (embedding initialisation for added tokens)

Adding domain or language words to a pretrained model's vocabulary shortens sequences, but
each new token needs an input embedding. The paper learns these embeddings by distilling the
frozen model's hidden states under the original subtokenization into a single new-token
embedding. It shows better downstream accuracy and behaviour preservation than random,
subtoken-mean, next-token-prediction and hyper-network initialisations.

This gym adds 1,891 biomedical and 2,000 French whole-word tokens to a frozen Qwen3-1.7B. On
held-out benchmark questions that contain these words, it scores three things for each
method's embeddings:

- multiple-choice accuracy;
- the KL divergence to the original model's predictions;
- how often the adapted model gives the same answer as the original model.

The benchmarks are the Open Medical-LLM multiple-choice tasks and FrenchBench. The reference
is the paper's method at the paper's settings. It recovers most of the gap between the
subtoken-mean initialisation and the original tokenization, and it beats the NTP baseline in
both settings.

---

# Problem Definition

Pretrained language models use a tokenizer that is fixed at pretraining time. Domain terms
and words of under-represented languages are split into several subtokens. This lengthens
sequences (more compute) and can hurt the model. Adding these words to the vocabulary as
single tokens shortens the sequences. However, each new token then needs an input embedding,
and a poor embedding changes how the model behaves.

**Task.** Add a fixed list of new whole-word tokens to a frozen causal language model
(Qwen/Qwen3-1.7B) and produce an input embedding for every new token. The adapted model reads
text with each listed word collapsed into its single new token. It should behave as the
original model does when it reads the same text with its original subtokens. The transformer
weights, the original embeddings and the output layer stay frozen. Only the new input
embedding rows are produced. New tokens are input-only: they are never predicted.

Two settings:

- **Biomedical domain adaptation.** 1,891 English biomedical words, e.g. `" mmHg"`,
  `" tenderness"`, `" gestation"`.
- **French language adaptation.** 2,000 French words, e.g. `" cheveux"`, `" peau"`,
  `" enfant"`.

Each token string includes its leading space, which is the form the word takes after a space.
A new token replaces exactly the original subtokens that spell `" word"` when the word stands
alone, i.e. preceded by a space and not part of a longer letter run.

**Inputs a method receives:**

- the frozen base model;
- the token lists (`data/<domain>_tokens.json`);
- 25 short corpus snippets per token (`data/<domain>_token_contexts.json`), drawn from PubMed
  abstracts for biomedical and from FineWeb-2 French for French;
- a visible development slice of benchmark questions (`eval/train/data/`).

A method may also use the frozen model itself, e.g. to run it or generate text with it.

**Output.** One artifact per domain at `checkpoints/<method>/<domain>/new_embeddings.pt`. It is
a torch file loadable with `torch.load(..., weights_only=True)`:
`{"tokens": [... exactly the listed token strings ...], "embeddings": FloatTensor[N, 2048]}`.

**What is measured.** Behaviour on held-out multiple-choice benchmark questions that contain
the new words, under the compressed tokenization. Compression is fixed by the token list
(about 5.7% fewer prompt tokens on biomedical questions and 11.8% on French questions), so
every valid submission gets the same speed-up. The question is how much of the original
model's behaviour and task accuracy it keeps.

---

# Method

The paper (Dobler, Elliott & de Melo, "Token Distillation: Attention-Aware Input Embeddings
for New Tokens", arXiv 2505.20133) proposes **Token Distillation** for initialising input
embeddings of tokens added to a pretrained model.

For a new token t* whose original tokenization is [t1, ..., tn], the method:

1. Takes snippets that contain t*. The paper retrieves them from a corpus, at most 25 per
   token, truncated to 50 tokens.
2. Runs the frozen model on each snippet with the original tokenization (teacher) and with t*
   as one token (student).
3. Optimises only the new embedding e* so that the student's last-layer hidden states match
   the teacher's (MSE, Eq. 1). The positions compared are the aligned positions that attend
   to t*, i.e. those after it.

Settings:

- Initialisation from the subtoken mean.
- AdamW without weight decay, batch 16, 1 epoch.
- Linear warm-up over the first half of the steps, then a constant learning rate. The
  learning rate is swept per method.
- Joint optimisation of all new embeddings (App. C.9).

The paper also reports:

- **Token Distillation + αNTP:** a next-token-prediction loss scaled by
  α = sg(L_TD / L_NTP).
- **Further training helps:** 2 epochs (App. D, Table 14), earlier target layers (Fig. 2) and
  model-generated contexts (App. C.8, Table 7).

Baselines in the paper and here:

- **Random:** a per-channel normal fitted to the original embeddings.
- **Subtoken mean.**
- **NTP:** next-token prediction on the same snippets, training only the new embeddings.

## This reproduction

- `method/token_distill.py` implements Eq. 1 and all the baselines above:
  `--method token_distillation | token_distillation_alpha_ntp | token_distillation_ntp | ntp | mean | random`.
- Tokenization: a new token is a whole word with its leading space, i.e. exactly one
  pre-tokenizer chunk of the byte-level BPE tokenizer. Teacher and student positions
  therefore align one to one.
- Paper settings:
  - 25 snippets per token, windows of 50 original tokens;
  - batch 16, 1 epoch, warm-up over half the steps then constant;
  - last-layer hidden states;
  - subtoken-mean initialisation.
- The learning rate was swept on the visible slice for Token Distillation and NTP
  (1e-4 … 3e-3). The best value was 3e-4 in both settings, for both methods; α-NTP uses
  Token Distillation's rate. These are the defaults of `scripts/method.sh` and
  `scripts/baseline.sh`.
- `scripts/reproduce.sh` reruns the whole reference set (about 1 h on one H100/H200) and then
  both evaluations.

## Deviations (scale only)

- **Model:** Qwen3-1.7B instead of the paper's 3B–8B models (the paper's French experiments
  include Qwen3-8B).
- **Tokens:** 1,891 biomedical and 2,000 French new tokens. They were selected with the
  paper's App. C.1/C.2 recipe from the evaluated benchmarks, filtered against a PubMed /
  FineWeb-2 sample, and capped at the 2,000 most frequent. The paper uses about 2,600 and
  11,600.
- **Evaluation:** zero-shot letter scoring on benchmark questions that contain a new token,
  not 5-shot `lm-evaluation-harness` on the full benchmarks.
- **Not reproduced:** the LLM-as-a-judge definition evaluation. Answer-level and
  distribution-level behaviour matching are measured instead.

---

# Evaluation

Two experiments, one per setting:

- `biomedical_benchmarks_qwen3_1_7b` (weight 0.6): questions from MedMCQA (validation),
  MedQA-USMLE (4 options, test) and six MMLU medical subjects (test), i.e. the multiple-choice
  tasks of the Open Medical-LLM leaderboard.
- `french_benchmarks_qwen3_1_7b` (weight 0.4): questions from FrenchBench: ARC-Challenge (fr),
  HellaSwag (fr), grammar, vocabulary and reading comprehension.

Only questions whose prompt contains at least one new token are used. They are split once
into a visible development slice (`eval/train/data/`: 1,627 biomedical, 1,743 French) and a
hidden test slice (`eval/test/`: 3,796 biomedical, 4,066 French). Both slices use the same
measurement.

**Protocol (zero-shot, letter answers).** Each question becomes a fixed prompt (a header, the
question, options `A.`–`D.`, then `Answer:` / `Réponse :`). The evaluator runs the frozen model
twice:

- once on the original tokenization;
- once on the compressed tokenization, with the submitted embeddings at the new-token
  positions.

**Metrics** (per experiment, recomputed by the evaluator from raw model outputs):

| metric | direction | coefficient | what it measures |
|---|---|---:|---|
| `accuracy_pct` (primary) | higher | 1.0 | % of questions where the highest-scoring letter (`" A"`–`" D"`) is the gold answer |
| `kl_to_original` | lower | 1.0 | mean KL(original ‖ adapted) between next-token distributions at aligned prompt positions, from the first new token to the end, averaged per question then over questions |
| `answer_match_with_original_pct` | higher | 1.0 | % of questions where the adapted model picks the same letter as the original tokenization (label-free) |

**Reference points.** The original tokenization is the target behaviour. It defines
`kl_to_original = 0` and an answer match of 100%, and it gets 43.97% (biomedical) and 49.88%
(French) accuracy on the hidden test. It is reported outside the ranked results because it
has no compression.

**Fixed by the evaluator:**

- the base model, which is checked against SHA-256 hashes;
- the token lists, the tokenization rule and the prompts;
- the questions, their answers and the test size.

The artifact's own metadata is never read, and method names are taken from directory names.

**Failed runs.** Each of the following scores the run as failed in that experiment:

- a missing domain artifact;
- a token set that differs from the list;
- a wrong shape, or non-finite values;
- non-finite model outputs;
- a base model that fails the hash check.

A failed run gets the worst value of every metric: accuracy 0, KL 10, answer match 0.

**Commands:**

- `bash scripts/evaluate_train.sh` scores every method under `checkpoints/` on the visible
  slice and writes `scoring/scores_train.json`. `scripts/evaluate.sh` writes the same numbers
  to `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` (no arguments) does the same on the hidden test and writes
  `scoring/scores_test.json`.

Neither script trains anything.

**Paper protocol, for context.** The paper evaluates 3B–8B models 5-shot with
`lm-evaluation-harness` on the same benchmark families, with about 2,600 (biomedical) and
11,600 (French) new tokens. Its numbers are kept in `scoring/reference.json` under
`_paper_reported`. They are not on this gym's scale (different models, shots and token
counts).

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 2.4h
- **Jobs**: 16 total (12 completed, 3 failed)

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

### [2026-12-13] - core_claim_plus (hardening)
- Rebuilt the gym at the paper's settings: 1,891 biomedical and 2,000 French whole-word tokens selected by the paper's App. C.1/C.2 recipe, 25 PubMed / FineWeb-2 snippets per token (50-token windows), batch 16, 1 epoch, warm-up over half the steps, LR swept per method (3e-4).
- Hidden test: 3,796 Open Medical-LLM and 4,066 FrenchBench questions containing a new token (eval/test only); scored by accuracy, KL to the original tokenization and answer match with the original.
- Paper direction reproduced on the hidden test: Token Distillation > NTP > subtoken mean > random in both settings (biomedical accuracy 42.6 vs 41.8 / 40.6 / 37.7, original 44.0; French 49.9 vs 45.0 / 41.2 / 37.0, original 49.9); the paper's stronger variants (2 epochs, earlier layer) score higher. See HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
