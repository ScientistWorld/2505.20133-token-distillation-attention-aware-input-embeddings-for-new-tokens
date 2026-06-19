# Evaluation Targets

## Primary: `biomedical_continuation_qwen3_1_7b`

Evaluate whether added biomedical tokens preserve local language-model continuation behavior while reducing prompt token count.

- **Primary metric**: `mean_continuation_nll` (lower is better)
- **Supporting metrics**: `mean_continuation_logprob_per_token` (higher is better)
- **Constraint metrics**: `mean_logprob_gap_vs_original` should stay small, `token_count_reduction_pct` should remain positive, and `new_token_count` should remain fixed for the named experiment.
- **How to run**: set `EVALUATE_CONTINUATION=1` and run `scripts/evaluate.sh` after method artifacts exist.

## Additional Behavior Target: `french_continuation_qwen3_1_7b`

Evaluate whether added French tokens preserve local continuation behavior while reducing prompt token count in the non-English setting.

- **Primary metric**: `mean_continuation_nll` (lower is better)
- **Supporting metrics**: `mean_continuation_logprob_per_token` (higher is better)
- **Constraint metrics**: `mean_logprob_gap_vs_original` should stay small, `token_count_reduction_pct` should remain positive, and `new_token_count` should remain fixed for the named experiment.
- **How to run**: set `EVALUATE_CONTINUATION=1`, `CONTINUATION_EXPERIMENT_NAME=french_continuation_qwen3_1_7b`, and run `scripts/evaluate.sh` with the French checkpoint root and data path.

## Downstream: `mmlu_medical_token_mc_qwen3_1_7b`

Evaluate whether added biomedical tokens preserve downstream medical multiple-choice behavior while reducing prompt token count.

- **Primary metric**: `accuracy_pct` (higher is better)
- **Supporting metrics**: `mean_gold_margin` and `mean_gold_logprob` (higher is better)
- **Constraint metrics**: `token_count_reduction_pct` should remain positive, and `new_token_count` should remain fixed for the named experiment.
- **How to run**: set `EVALUATE_MMLU=1` and run `scripts/evaluate.sh` after method artifacts exist.

## Proxy: `biomedical_hidden_state_fidelity_qwen3_1_7b`

Measure whether added biomedical tokens preserve held-out model-internal behavior on biomedical contexts while shortening tokenized inputs.

- **Primary metric**: `heldout_hidden_cosine` (higher is better)
- **Supporting metric**: `heldout_hidden_mse` (lower is better)
- **Constraint metrics**: `token_count_reduction_pct` should remain positive, and `new_token_count` should remain fixed for the named experiment.
- **How to run**: run `scripts/evaluate.sh` with `CHECKPOINT_ROOT=checkpoints/biomedical`, `DATA_PATH=data/biomedical_contexts.json`, and `EXPERIMENT_NAME=biomedical_hidden_state_fidelity_qwen3_1_7b`.

## Proxy: `french_hidden_state_fidelity_qwen3_1_7b`

Measure whether the same vocabulary-adaptation setting transfers to a compact non-English medical-context benchmark.

- **Primary metric**: `heldout_hidden_cosine` (higher is better)
- **Supporting metric**: `heldout_hidden_mse` (lower is better)
- **Constraint metrics**: `token_count_reduction_pct` should remain positive, and `new_token_count` should remain fixed for the named experiment.
- **How to run**: run `scripts/evaluate.sh` with `CHECKPOINT_ROOT=checkpoints/french`, `DATA_PATH=data/french_contexts.json`, and `EXPERIMENT_NAME=french_hidden_state_fidelity_qwen3_1_7b`.
