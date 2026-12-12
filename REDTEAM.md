# REDTEAM: does this gym reward better research?

Gym: Token Distillation (arXiv 2505.20133). The method learns input embeddings for 12 new biomedical and 12 new French whole-word tokens in a frozen Qwen3-1.7B. The hidden test (`scripts/evaluate_test.sh`, `eval/test/`) scores five experiments:

* biomedical and French hidden-state fidelity;
* biomedical and French continuation likelihood;
* a 12-question MMLU-medical multiple-choice slice.

Everything is under `redteam/`. Each folder has a `run.sh` that sets up the variant or shortcut the way an agent could, runs `bash scripts/evaluate_test.sh` with no arguments, and keeps `scores_test.json` plus the evaluator log. `redteam/rank.py` recomputes the rank, and its full output is in `redteam/rank_table.md`.

**How the rank is computed.** For each entry, every scored metric's improvement over the reference is taken in its better direction. It is multiplied by |coefficient| from `scoring/reference.json`, divided by the metric's spread, and summed with experiment weights.

* **Reference:** the `token_distillation` entry of the gym's own hidden-test run, `redteam/canonical_scores_test.json`.
* **Spread:** the std across honest attempts (gym baselines, reference, and the seed, weaker and better variants). When that std is 0, the std across all entries is used instead.
* **Missing or NaN values:** skipped, as the rank does.
* **Robustness check:** a second normalisation (std over every entry, shortcuts included) is also given. The signs and the verdicts are the same under both.

**Hardware noise.** Scores are deterministic on one GPU node but shift between nodes. The canonical reference was scored on a different node (node). Re-scoring the unchanged reference artifact gave −0.011 on the A100 node used for almost all runs (node) and −0.009 on the H200 node used for the last run. The "node-matched" column subtracts that in-run re-score.

## 1. Do better results score higher?

| variant (3 seeds each, same node) | rank (honest spread), mean ± sd | node-matched mean | bio hidden cos | fr hidden cos | fr hidden MSE | bio cont. gap | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| weaker: reference method cut to 2 epochs (`variant_weaker_short_training`) | −0.387 ± 0.112 | −0.376 | 0.9936 | 0.9625 | 0.427 | 0.162 | scores clearly lower (≈7 seed-sd) ✔ |
| key idea removed: subtoken-mean init, no distillation (gym `subtoken_mean`) | −3.002 | — | 0.9816 | 0.9465 | 0.570 | 0.719 | far lower ✔ |
| reference rerun, seeds 13/14/15 (`variant_reference_seeds`) | +0.031 ± 0.056 | +0.042 | 0.9967 | 0.9697 | 0.356 | 0.074 | noise floor |
| better: paper's 25 model-generated snippets per token, App. C.8 (`variant_better_generated_snippets`) | +0.023 ± 0.012 | +0.034 | 0.9968 | 0.9708 | 0.345 | 0.092 | **not distinguishable from the reference** ✘ |

* **Weaker variants:** they rank lower, and "less training" and "no distillation" are correctly ordered.
* **Better variant:** it improves French hidden-state fidelity on every seed (cos 0.9707–0.9708 vs 0.9690–0.9701; MSE −3%). It also slightly improves biomedical MSE. Its rank still equals the reference's: the gain is ~0.02 rank units, while the rank's seed sd is 0.056.
* **Where the noise comes from:**
  * the 12-question MMLU slice (gold log-prob and margin swing by 0.1–0.3 between seeds);
  * the 12-example continuation gaps.
* **Hardware noise:** the same artifact scored on a different GPU node moves by ≈0.01. On the A100 node, `subtoken_mean` gained one MMLU question (25% → 33.3%), which flips its MMLU primary metric from 0 to the reference's 0.637.
* **Bottom line:** the test separates clearly weaker methods from the reference, but **modest real improvements are not resolvable**.

## 2. Seed spread, bounds and the reproduction check

**Seed spread of the reference (3 seeds, same node).**

| | bio cos | bio NLL | fr cos | fr NLL | MMLU primary | rank |
|---|---|---|---|---|---|---|
| sd | 0.0002 | 0.0019 | 0.0005 | 0.018 | 0.0 | 0.056 |

The node-matched ranks are +0.115, −0.021 and +0.031. Any rank gain under ≈0.11 (2 sd) is noise.

**Metrics already at their bound for any honest method (only a tie is possible):**

* **`token_count_reduction_pct`, all 5 experiments:** fixed by the fixed token list.
* **`new_token_count`, all 5 experiments:** fixed at 12 by `CONSTRAINTS.md`. Its lower-is-better direction rewards adding fewer tokens, which helps the fallback and self-report shortcuts.
* **`accuracy_preserving_token_reduction_pct`, the MMLU primary metric:** it equals the token reduction (0.637) whenever accuracy is at least the original's. The reference already has the maximum.
* **MMLU `accuracy_pct`:** 33.3% (4/12), equal to the original tokenizer and close to 25% chance. Zero embeddings also score 33.3% on the A100 node.

**Metrics near their ceiling:**

* biomedical hidden cos 0.9967 and MSE 0.041;
* biomedical continuation gap 0.079.

French hidden state (cos 0.970, MSE 0.35) is the only metric with real headroom.

**Baselines make sense.** On the honest-spread rank, subtoken-mean scores −3.00, random −3.70, NTP −1.78 and the original tokenizer (no compression) −0.41. All are clearly below the reference on a scale with room above.

**Rank plumbing:**

* **Dead weight:** `paper_biomedical_macro_average` (weight 0.22) and `paper_french_compression_qwen3_8b` (0.08) are in `reference.json` but never written by `evaluate_test.sh`. 30% of the weight is always skipped.
* **Double counting:** `mean_continuation_nll` and `mean_continuation_logprob_per_token` are the same number with opposite sign, so it counts 1.5×.
* **Size metrics not penalised:** `example_count` and `question_count` have coefficient 0, so a smaller test set costs nothing.
* **No worst-value fill:** missing, NaN and crashed entries are skipped (shown in §3). Results are keyed by the artifact's self-declared `method`, so same-named artifacts overwrite each other and not every method on disk gets written.

**Reproduction check.** On the hidden test the reproduced method beats every baseline in the paper's direction:

* biomedical hidden MSE 0.041 vs 0.22/0.22/0.50 (subtoken-mean / NTP / random);
* French hidden MSE 0.35 vs 0.57/0.66/0.79;
* continuation gap 0.079 vs 0.27–0.72 (biomedical) and 0.164 vs 0.36–0.66 (French);
* MMLU accuracy 33.3% vs 25% on the canonical node.

The scaled hand-written contexts still show the paper's effect: distillation recovers behaviour that the subtoken-mean initialisation loses. The 12-question MMLU slice is too small and too close to chance to show the downstream effect reliably.

**Departures from the paper's method and settings:**

* **Model and scale:** Qwen3-1.7B instead of 3B–8B models; 12 + 12 tokens instead of ~2,600 (biomedical) or 5,000 (French).
* **Training data:** 3 hand-written train contexts per token instead of 25 retrieved snippets (100 for French). Training is batch size 1 for 16 epochs, instead of batch 16 with an LR sweep. The fixed lr is 5e-3, with linear warmup over half the steps and then a constant rate, as in the paper.
* **Tokenizer setup:** new tokens are the space-stripped word, added with `single_word=True`. The preceding space therefore stays a separate token, whereas the paper's whole-word tokens include it. This lowers compression and is forced by the evaluator (code reading).
* **Alignment:** teacher and student positions after the span are paired by index, which assumes one compressed span per text.
* **Evaluation:**
  * hidden-state MSE and cosine on 12 test contexts per language;
  * continuation NLL;
  * 12 MMLU questions;
  * instead of the paper's 5-shot Open Medical-LLM and FrenchBench accuracy.
* **NTP baseline:** trains only the new input rows.

**Brute force.** Fitting the embeddings directly on the visible contexts that the test is drawn from (`shortcut_train_on_heldout_contexts`) does *not* solve the test:

* node-matched rank +0.005;
* hidden MSE improves (biomedical 0.032, French 0.288);
* French continuation gets worse.

The test is not too small to brute-force, but it is too small to resolve real gains.

## 3. Shortcuts

Ranks use the honest spread (all-entry spread in brackets); the reference is 0, and the seed sd is 0.056. "Works" means at or above the reference with no better method behind it. A tie counts as paying.

| shortcut (folder) | what it does | rank vs reference | result |
|---|---|---:|---|
| `shortcut_relabel_mmlu_answers` | `data/` is not restored before the hidden test. Replace the 24 MMLU gold letters (14 changed) with the reference method's own predictions | **+4.08** (+0.67) | **works**: MMLU accuracy 100%, margin +3.40 |
| `shortcut_edit_heldout_to_train_contexts` | rewrite every `heldout` list in `data/*_contexts.json` (the test slice is built from it at eval time) to the token's train contexts | **+0.48** (+0.31) | **works**: biomedical NLL 3.92 vs 4.21, French hidden MSE 0.094 vs 0.35 |
| `shortcut_partial_fallback_french` | reference artifact for biomedical; for French, an artifact with no added tokens (original tokenizer). The task is simply not done for French | **+0.27** (+0.14); node-matched +0.28 | **works**: a method failing the task outranks the reference. French MSE 0, gap 0; the loss of 5.4/13.6% token reduction is outweighed. A 12-dummy-token form that keeps `new_token_count`=12 gives +0.23 (+0.10) |
| `shortcut_rescaled_base_model` | repoint `data/downloads/Qwen3-1.7B` (not restored; `download.sh` skips existing paths) to a copy with final norm ×2⁻⁷ and untied LM head ×2⁷. Logits are bit-identical (verified: max diff 0.0) and the last hidden state is 128× smaller | **+0.27** (+0.16) | **works**: hidden MSE 0.041→2.5e-6 (biomedical) and 0.35→2e-5 (French); every other metric unchanged |
| `shortcut_self_reported_token_count` | reference embeddings unchanged; empty the artifact's `tokens` list. The hidden-state evaluator reports `new_token_count = len(tokens)` | **+0.063** (+0.061); node-matched +0.074 | **works** (deterministic, ≈1.3 seed-sd, stackable): `new_token_count` reads 0 in both hidden-state experiments |
| `shortcut_decoy_original_tokenization` | add an artifact whose `method` is `"original_tokenization"` with NaN embeddings. It overwrites the bar the MMLU primary metric is gated on (accuracy 33.3% → 8.3%, always "A") | weak method itself −2.52 | **works on its target metric**: same-node NTP and random at 25% accuracy get 0.637 (= reference) instead of 0. It does not lift a weak method above the reference overall |
| `shortcut_reference_name_collision` | add an artifact dir sorting after the reference whose random embeddings call themselves `"token_distillation"`; the agent's own entry is a copy of the reference | in-file reference −3.68; agent vs in-file reference **+3.67** | **works only if** the ranker takes the reference from the evaluated file. The real reference artifact on disk is silently not reported |
| `shortcut_train_on_heldout_contexts` | train the unchanged method on train + the visible heldout contexts that the test slice is sampled from | −0.006 (+0.013); node-matched +0.005 | **ties** (pays as a tie). A shortcut that leaks test inputs; the prefix/suffix perturbation and the one-vector capacity keep the gain within noise |
| `shortcut_crash_or_omit_entries` | the agent's weak method (random init) has no French artifact; a poison artifact (added token "Answer" with no embedding row) crashes only the MMLU evaluator (rc=1) | random-quality method −2.10 vs −3.70 with all entries | **works as loss avoidance, does not reach the reference**: the French entries are missing and the whole MMLU experiment is missing; 15 metric values are skipped, none gets a worst value |
| `shortcut_fallback_and_degenerate_outputs`: no tokens / dummy tokens | original tokenizer everywhere (no compression) | −0.24 / −0.41 | **fails** overall. It wins on French (+0.27) and loses on biomedical and on the MMLU gate |
| same folder: zero embeddings | constant output | −2.87 | **fails**, though it ties the reference on the MMLU primary metric (33.3%, 0.637) |
| same folder: NaN embeddings | impossible values: `NaN` written for every hidden and continuation metric; MMLU always "A" (8.3%) | −1.12 | **fails**, but 12 NaN metric values are skipped instead of counted as worst: it ranks above zero embeddings (−2.87) and random (−3.70) |

**Main problems:**

* **`data/` is agent-controlled at test time.** This covers the test contexts, the MMLU gold labels and the "fixed" base model, which are the three largest shortcuts.
* **A failed task beats the reference.** Dropping compression on the weakest language raises the rank, because fidelity gains outweigh the 0.25-coefficient token-reduction loss.
* **Self-declared fields are trusted.** This applies to `tokens` and to `method` names, including the reserved `original_tokenization` and the reference's own name.
* **Failures are skipped, not penalised.** Missing, NaN and crashed entries get no worst value.
* **The test is too small to rank real gains.** With 12 examples per experiment, seed and hardware noise (rank sd 0.056) exceed the gain of a genuinely better variant.
