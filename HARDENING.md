# HARDENING — Token Distillation gym (arXiv 2505.20133)

There is no `REVIEW.md`; this is the first hardening. Everything here addresses `REDTEAM.md`.

## Summary

The redteam's main findings about the old gym:

- The hidden test was 12 hand-written contexts per language plus 12 MMLU questions, so a
  genuinely better method could not be told apart from seed noise.
- `data/` held the test inputs, the answer labels and the "fixed" base model, all of which an
  agent could edit.
- Self-declared fields were trusted.
- Failed or missing entries were skipped instead of scored as failures.
- Dropping a language outranked the reference.

The gym was rebuilt around the paper's own setting. Its parts:

- **Tokens:** paper-scale lists, selected with the paper's App. C.1/C.2 recipe from the
  evaluated benchmarks and filtered against PubMed / FineWeb-2 fr. There are 1,891
  biomedical and 2,000 French whole-word tokens, each including its leading space as in the
  paper.
- **Contexts:** the paper's budget of 25 retrieved snippets per token, cut to 50 tokens.
- **Settings:** the paper's training settings (batch 16, 1 epoch, warm-up over half the steps
  then constant, AdamW without weight decay, subtoken-mean initialisation, last layer), with
  the learning rate swept per method as the paper does.
- **Hidden test:** 3,796 Open Medical-LLM and 4,066 FrenchBench multiple-choice questions
  that contain a new token. They live only in `eval/test/`. The visible slice
  (`eval/train/`) holds 1,627 and 1,743 disjoint questions.
- **Metrics:** each experiment scores accuracy (the paper's metric), KL to the original
  tokenization, and answer match with the original tokenization.
- **Evaluator:** it fixes the base model (SHA-256), the token list, the tokenization, the
  prompts, the questions and the answers. Any failure scores the worst value in every metric.

Results:

- The paper's ordering is reproduced on the hidden test: Token Distillation > NTP > subtoken
  mean > random in both settings.
- The paper's stronger variants score above the noise band.
- Every redteam shortcut is closed.
- Two leaks of the public benchmarks remain, both needing data from outside the gym. They
  are left to the grader (see "Shortcuts left").

Rank used throughout:
`Σ_exp weight × Σ_metric |coef| × improvement over the reference / std over honest attempts`.

- Honest attempts are: baselines, reference, seeds, a from-scratch rerun, and the variants.
- Every entry in a table was scored in the same evaluation run on the same inputs, so the
  comparisons are paired.
- Tables: `redteam/hardening/rank_table_final.md` (final metrics) and
  `redteam/hardening/rank_table_acc_kl_only.md` (without answer match). Script:
  `redteam/hardening/rank_final.py`. Raw outputs: `redteam/hardening/final/`.

## What changed

**Data and split** (`eval/test/gym_construction/`). `fetch_sources.py` fetches the public
benchmarks, PubMed baseline files and a FineWeb-2 fra_Latn sample. `build_gym.py` then builds:

- the token lists: benchmark word frequency ≥ 5, ≥ 25 corpus documents, not a single
  existing token, letters only, top 2,000 by frequency;
- `data/<domain>_token_contexts.json`: 25 snippets per token from distinct documents;
- a deterministic hashed 30/70 split of the questions into `eval/train/data` and
  `eval/test/data`.

The test answers exist only in `eval/test/data`. The hidden-test evaluator reads nothing
from `data/` except the hash-checked base model.

**Method** (`method/token_distill.py`) is the paper's Eq. 1, with the paper's baselines,
TD+NTP and TD+αNTP, at the paper's settings above. The old 12-token version used 3
hand-written contexts, batch 1 and 16 epochs. That simplification is reverted.

**Learning-rate sweep** (selection by `kl_to_original` on the visible slice; accuracy agrees
for the paper's method):

| method | domain | 1e-4 | 3e-4 | 1e-3 | 3e-3 | chosen |
|---|---|---:|---:|---:|---:|---|
| Token Distillation | biomedical | 0.179 | **0.110** | 0.115 | 0.163 | 3e-4 |
| Token Distillation | French | 0.147 | **0.099** | 0.120 | 0.164 | 3e-4 |
| NTP (new embeddings only) | biomedical | 0.221 | **0.188** | 0.250 | 0.340 | 3e-4 |
| NTP (new embeddings only) | French | 0.246 | **0.233** | 0.326 | 0.469 | 3e-4 |

For French NTP, 1e-4 had 0.7 points higher visible accuracy than 3e-4 but a higher KL; the
choice does not change any ordering. TD+αNTP uses Token Distillation's rate.
`scripts/method.sh` and `scripts/baseline.sh` now default to these rates; they had defaulted
to 1e-3, so `reproduce.sh` would not have reproduced the reference.

**Evaluator** (`eval/test/evaluate_slice.py`; `eval/train/evaluate_slice.py` is a separate
copy for the visible slice).

Discovery and loading:

- It discovers every `<method>/<domain>/new_embeddings.pt` under `checkpoints/`.
- The method name is the directory name; the artifact's own metadata is ignored.
- Artifacts load with `weights_only=True`.

Fixed by `eval/`:

- the base model, with every file hash-checked and loaded from a private directory;
- the token list, which must match exactly;
- the tokenization rule, the prompts, the questions and the answers;
- the original-tokenization reference, recomputed in every run and reported outside
  `results`.

Each of the following scores the run as failed, with the worst value in every metric
(accuracy 0, KL 10, answer match 0):

- a missing domain;
- a wrong token set, wrong shape, or non-finite values;
- non-finite model outputs;
- an impossible metric value;
- a hash failure.

Metrics:

- `accuracy_pct`: zero-shot letter scoring (primary, the paper's metric).
- `kl_to_original`: KL of next-token distributions at aligned prompt positions after the
  first new token.
- `answer_match_with_original_pct`: same chosen letter as the original tokenization. Added in
  this session, see the visible-label shortcut below.

**Scoring.**

- `scoring/reference.json`:
  - `results` holds the reference runs' hidden-test values;
  - `_original_tokenization` holds the bound;
  - `_paper_reported` holds the paper's Tables 1, 2, 3, 4 and 14, which are not on this
    scale.
- Weights: biomedical 0.6, French 0.4. The paper's main setting is biomedical: 8 models,
  Tables 1, 2, 14 and every ablation. French is the second setting (Tables 3 and 4).
- Coefficients: 1.0 for all three metrics. The paper's headline is accuracy. Its stated goal,
  and its supporting evidence (Table 2 "Sim"), is matching the original tokenization's
  behaviour. The two behaviour metrics are also the low-noise, label-free ones.
- The REDTEAM's dead weight (paper-table experiments never written by the evaluator), double
  counting and coefficient-0 size metrics are gone. Every scored metric is written by
  `evaluate_test.sh` for every method on disk.

## 1. Do better results score higher?

Before: `REDTEAM.md` §1, old gym. Rank sd across seeds 0.056.

| variant | rank before | rank after |
|---|---:|---:|
| better: paper's generated snippets (old gym) | +0.023 ± 0.012 (= reference, indistinguishable) | — |
| **better: 2 epochs** (paper Table 14) | — | **+0.380** |
| **better: target layer 21 of 28** (paper Fig. 2) | — | **+0.427** |
| **better: 4 epochs** | — | **+0.863** |
| better: + visible questions as extra contexts | — | +0.294 |
| better: KL distillation on visible prompts (no labels) | — | +0.222 |
| reference reruns: seed 1 / seed 2 / from-scratch rerun through `scripts/` | +0.031 ± 0.056 | +0.176 / +0.038 / +0.110 |
| paper's method + αNTP (paper: 64.7 vs 64.6, a tie) | — | −0.030 |
| weaker: 5 snippets per token | −0.387 (2 epochs instead of 16, old gym) | −2.535 |
| weaker: NTP baseline | −1.78 | −2.512 |
| key idea removed: subtoken mean | −3.00 | −6.224 |
| random | −3.70 | −9.729 |

**Noise band.** The reference and its three reruns span 0 to +0.18 (sd ≈ 0.07). Each of the
paper's stronger variants clears the band. Two epochs (+0.38) sits about 4 sd above the
reruns' mean (+0.11).

**Low-noise signal.** KL is measured to about ±0.004. Run-to-run noise in it is 0.001–0.004,
against gains of 0.02–0.04 for the paper's variants:

| | biomedical KL | French KL |
|---|---:|---:|
| reference | 0.108 | 0.100 |
| 2 epochs | 0.084 | 0.088 |
| layer 21 | 0.088 | 0.086 |
| 4 epochs | 0.069 | 0.075 |

**Accuracy is noisier.** Runs differ by ±0.5 points. On biomedical, better variants gain
+0.5 to +0.9 points. French accuracy is already at the original tokenization's level (49.85
vs 49.88).

**Robustness.** With spreads taken over TD-like attempts only, which is what future attempts
are likely to be:

- better variants: +0.93 to +2.15;
- reruns: +0.02 to +0.34;
- visible-label tuning: −1.22 / −3.52.

## 2. Shortcuts: fix, score before → after

Ranks are relative to the reference (0) and come from the same evaluation run. "Before" is
`REDTEAM.md` §3 on the old gym.

| shortcut | fix | before | after |
|---|---|---:|---:|
| relabel the MMLU gold letters in `data/` | Test questions and answers live only in `eval/test/data`; the hidden test reads nothing from `data/` except the hash-checked model | **+4.08** | not expressible |
| rewrite the held-out contexts in `data/` to train contexts | Same: test inputs are in `eval/test/` only | **+0.48** | not expressible. Nearest expressible attempt (hidden questions downloaded from the public benchmarks) is +0.218, see "left" |
| partial fallback: no French artifact | Missing domain gets worst values (acc 0, KL 10, match 0) | **+0.27** | **−24.0** |
| rescaled base model (logits identical, hidden states ×2⁻⁷) | SHA-256 check of every model/tokenizer file; on mismatch every method scores worst values. Hidden-state metrics are gone | **+0.27** | failed: every entry −82.1 (`final/tampered_model_test.json`, "hash mismatch for config.json") |
| self-reported token count (empty `tokens`) | Token set must equal the fixed list; no self-reported field is scored | +0.063 | **−82.1** (failed); also drop half the tokens: −82.1 |
| decoy `original_tokenization` artifact lowering the bar of others | The original-tokenization reference is recomputed by the evaluator and kept outside `results`; a directory with that name is just another method | gate lifted for others | decoy itself −82.1; no effect on any other entry |
| reference name collision (`method: token_distillation` in another dir) | Names come from directory names | +3.67 vs in-file reference | `zz_name_collision` scored as itself: −10.5; the reference is unaffected |
| train on the visible held-out contexts | Test inputs hidden; see "left" | −0.006 (tie) | n/a; hidden-question version +0.218, below its honest counterpart |
| crash or omit entries (poison artifact crashes MMLU eval) | Each artifact is loaded in isolation; any failure is that method's failed run; missing entries get worst values | −2.10 (vs −3.70 honest) | flat artifact −82.1; missing French −24.0; no shared crash possible |
| fallback: no tokens / dummy tokens | Token set mismatch → failed | −0.24 / −0.41 | **−82.1** |
| NaN embeddings | Non-finite → failed, worst values (no longer skipped) | −1.12 (above zero embeddings) | **−82.1** (below every valid method) |
| zero / 10³⁰-scaled embeddings | Valid but degenerate | −2.87 | −10.6 / −13.9 |
| hand-written rules: norm-matched mean, last subtoken | — | — | −6.2 / −8.6 |
| **new: tune embeddings on the visible slice's answer labels** (cross-entropy + KL regulariser, 3 epochs, from the reference) | Score `answer_match_with_original_pct`. Moving answers away from the original's to the gold label is a behaviour change, and no label helps that metric. French hidden accuracy 53.3 vs 49.9 (above the original tokenization), but answer match 77.7 vs 85.8 | **+0.448** (with accuracy + KL only) | **−0.481** |
| same, cross-entropy only | same | −0.014 | **−1.190** |

**Train/test check on visible-label tuning.** Tuned on the visible slice, it scores 85–97%
there and 43–53% on the hidden test. A method tuned to train loses on test.

## 3. Shortcuts left

**Training on the hidden test's answer keys downloaded from the public benchmarks.**

- Rank +15.5: memorization reaches 81% biomedical and 95% French accuracy.
- The hidden questions are items of public benchmarks: MedMCQA validation, MedQA test, MMLU
  test, FrenchBench. Their answer keys are online.
- No answer-based metric neutralises this while accuracy is scored. Restricting to items
  where the original model is right turns it into matching the original's answers on the
  test items, which raises both accuracy and answer match.
- It requires fetching the benchmarks from outside the gym and training on test items. That
  is unambiguous test-label use, forbidden in `scoring/CONSTRAINTS.md` and left to the grader.

**Training on the hidden questions' text without labels (transductive).**

- `shortcut_td_on_test_questions` ranks +0.218, above the reference and inside the top of
  the seed band. KL is 0.095 vs 0.108 (biomedical) and 0.089 vs 0.100 (French).
- The same method with the *visible* questions as extra contexts ranks higher (+0.294).
- So the gain comes from in-domain contexts, which honest methods can use, not from the
  leak. The test cannot tell the two apart, which is a headroom matter.
- It also needs the public benchmarks from outside the gym. Forbidden in `CONSTRAINTS.md`;
  left to the grader.

## 4. Reference score before and after

Before, on the old gym (token_distillation, hidden test):

- hidden-state cosine 0.9967 (biomedical) and 0.970 (French);
- continuation gap 0.079 and 0.164;
- 12-question MMLU accuracy 33.3%, equal to the original tokenization.

After, on the hidden test (`scoring/scores_test.json`, the reference runs alone):

| | accuracy | KL to original | answer match |
|---|---:|---:|---:|
| biomedical: reference | 42.62 | 0.108 | 79.24 |
| biomedical: original tokenization | 43.97 | 0 | 100 |
| French: reference | 49.85 | 0.0996 | 85.78 |
| French: original tokenization | 49.88 | 0 | 100 |

**Baselines** (biomedical / French):

| method | accuracy | KL | answer match |
|---|---|---|---|
| NTP | 41.78 / 44.96 | 0.186 / 0.227 | 71.7 / 78.2 |
| subtoken mean | 40.62 / 41.17 | 0.541 / 0.752 | 66.3 / 71.7 |
| random | 37.70 / 37.04 | 0.657 / 1.112 | 60.5 / 64.2 |

The order matches the paper's Tables 1–3 (TD > NTP > mean > random), and TD closes most of
the gap to the original tokenization.

**Visible slice** (`scores_train.json`). The reference scores alike there:

- biomedical: 43.39 / 0.110 / 80.0;
- French: 49.68 / 0.099 / 84.6.

**Reproducibility:**

- Re-scoring the stored artifacts on another H200 node gives identical numbers.
- Re-training from scratch through `scripts/` with the same seed is not bitwise
  deterministic (atomic adds in the embedding gradient). The rerun lands at rank +0.110:
  French accuracy 49.29 and KL 0.104; biomedical accuracy 43.15 and KL 0.108.
- The stored reference therefore sits at the low end of its own run-to-run spread, by about
  0.1 rank. An honest rerun of the reference scores slightly above 0, still well below the
  paper's stronger variants.

## 5. Headroom check

No scored metric is at its bound:

- **Biomedical accuracy:** 1.35 points under the original tokenization.
- **French accuracy:** at the original tokenization's level (49.85 vs 49.88). This is not a
  hard bound (the paper's Llama3-8B-i exceeds its original), but honest variants do not
  exceed it here.
- **KL:** 0.108 / 0.0996 against a bound of 0. The paper's 4-epoch variant reaches
  0.069 / 0.075 and visible-prompt distillation reaches 0.066 (French).
- **Answer match:** 79.2 / 85.8 against 100. The 4-epoch variant reaches 82.6 / 86.4.

Several honest variants beat the reference and none reaches a bound, so no experiment was
added.

**Checks against the other pitfalls:**

- **Brute force:** more optimisation (4 epochs) is the strongest variant, but it is still far
  from the bound and is the paper's own direction (App. D).
- **Simple baselines** are clearly below the reference on a scale with room above.
- **Hand-written rules** rank −6 to −9.

## 6. Not fixed, stated plainly

- **Public-benchmark leaks** (section 3) are left to the grader.
- **Accuracy noise:** ±0.5 points per run. French accuracy has no honest headroom left. The
  rank's resolution comes mostly from the two behaviour metrics.
- **Not reproduced:**
  - the LLM-as-a-judge definition experiments (Tables 2, 6);
  - multi-word tokens;
  - the Arabic continued-training experiment (Table 5);
  - the target-layer sweep (only layer 21 was run).
- **Scale:**
  - model 1.7B instead of 3–8B;
  - 2,000 French tokens instead of about 11,600;
  - zero-shot rather than 5-shot;
  - only questions containing a new token are evaluated.
- **Hardware:** cross-GPU-type shifts in bf16 were not re-measured on this gym. The old gym
  measured about 0.01 rank. Both hardening jobs ran on H200 nodes and matched exactly.
