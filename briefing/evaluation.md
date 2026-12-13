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
