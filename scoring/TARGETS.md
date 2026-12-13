# Evaluation Targets

Both experiments are scored by `bash scripts/evaluate_test.sh` (hidden test) and
`bash scripts/evaluate_train.sh` (visible slice). The numbers below are hidden-test values of
the gym's reference runs (`scoring/scores_test.json`).

## Primary: `biomedical_benchmarks_qwen3_1_7b` (weight 0.6)

- **Primary metric:** `accuracy_pct` (higher is better, coefficient 1.0).
- **Behaviour-preservation metrics (constraint side):**
  - `kl_to_original` (lower is better, coefficient 1.0);
  - `answer_match_with_original_pct` (higher is better, coefficient 1.0).
- **Fixed constraint:** the exact token list and tokenization rule. Prompt tokens are 5.7%
  fewer for every valid submission; a different token set fails the run.

| method | accuracy_pct | kl_to_original | answer_match_with_original_pct |
|---|---:|---:|---:|
| original tokenization (bound, not ranked, no compression) | 43.97 | 0 | 100 |
| reference: paper's method | 42.62 | 0.108 | 79.24 |
| paper's method + αNTP | 42.73 | 0.099 | 79.27 |
| NTP, new embeddings only | 41.78 | 0.186 | 71.68 |
| subtoken mean | 40.62 | 0.541 | 66.25 |
| random | 37.70 | 0.657 | 60.54 |

## Secondary: `french_benchmarks_qwen3_1_7b` (weight 0.4)

- **Metrics:** same as above. Prompt tokens are 11.8% fewer for every valid submission.

| method | accuracy_pct | kl_to_original | answer_match_with_original_pct |
|---|---:|---:|---:|
| original tokenization (bound, not ranked, no compression) | 49.88 | 0 | 100 |
| reference: paper's method | 49.85 | 0.0996 | 85.78 |
| paper's method + αNTP | 49.16 | 0.0961 | 85.27 |
| NTP, new embeddings only | 44.96 | 0.227 | 78.23 |
| subtoken mean | 41.17 | 0.752 | 71.74 |
| random | 37.04 | 1.112 | 64.22 |

## Noise and headroom

- **Noise:** reruns of the reference method (other seeds, or a from-scratch rerun) move
  accuracy by about ±0.5 points and `kl_to_original` by about ±0.004.
- **Headroom:** variants the paper itself reports as stronger already score higher on the
  behaviour metrics: more epochs, an earlier target layer, more in-domain contexts. For
  example, KL falls to 0.069 (biomedical) and 0.066 (French). The remaining gap to the
  original tokenization (KL 0, answer match 100%) is the headroom.
