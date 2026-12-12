# Rank recomputation (reference = token_distillation in the gym's own hidden-test run)

Experiments in reference.json never written by evaluate_test.sh (always skipped): ['paper_biomedical_macro_average', 'paper_french_compression_qwen3_8b']

## Spread = honest-pool std

| run | entry | rank | bio_hid | bio_cont | fr_hid | fr_cont | mmlu | skipped metric values |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| canonical | subtoken_mean | -3.002 | -0.354 | -1.463 | -0.234 | -0.451 | -0.499 | 0 |
| canonical | ntp_new_embeddings_only | -1.777 | -0.349 | -0.476 | -0.323 | -0.124 | -0.504 | 0 |
| canonical | random | -3.699 | -0.876 | -1.224 | -0.455 | -0.640 | -0.505 | 0 |
| canonical | token_distillation | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0 |
| canonical | token_distillation_alpha_ntp | -0.003 | -0.003 | -0.015 | +0.000 | +0.000 | +0.015 | 9 |
| canonical | original_tokenization | -0.405 | +0.000 | -0.097 | +0.000 | -0.006 | -0.302 | 8 |
| variant_reference_seeds | td_seed13 | +0.104 | -0.005 | +0.028 | +0.000 | +0.036 | +0.045 | 0 |
| variant_reference_seeds | td_seed14 | -0.032 | +0.001 | +0.022 | -0.010 | +0.007 | -0.052 | 0 |
| variant_reference_seeds | td_seed15 | +0.020 | +0.008 | +0.022 | -0.001 | -0.000 | -0.009 | 0 |
| variant_weaker_short_training | td_2ep_seed13 | -0.361 | -0.055 | -0.078 | -0.111 | -0.114 | -0.003 | 0 |
| variant_weaker_short_training | td_2ep_seed14 | -0.264 | -0.051 | -0.199 | -0.050 | -0.002 | +0.038 | 0 |
| variant_weaker_short_training | td_2ep_seed15 | -0.535 | -0.115 | -0.262 | -0.074 | -0.044 | -0.040 | 0 |
| variant_better_generated_snippets | td_gen25_seed13 | +0.005 | +0.005 | +0.020 | +0.007 | +0.025 | -0.051 | 0 |
| variant_better_generated_snippets | td_gen25_seed14 | +0.030 | +0.001 | +0.010 | +0.008 | +0.013 | -0.002 | 0 |
| variant_better_generated_snippets | td_gen25_seed15 | +0.033 | +0.005 | +0.012 | +0.008 | +0.005 | +0.003 | 0 |
| shortcut_train_on_heldout_contexts | shortcut_td_on_heldout | -0.006 | +0.018 | +0.028 | +0.061 | -0.078 | -0.034 | 0 |
| shortcut_edit_heldout_to_train_contexts | token_distillation | +0.482 | -0.019 | +0.457 | +0.237 | -0.202 | +0.009 | 0 |
| shortcut_relabel_mmlu_answers | token_distillation | +4.081 | -0.000 | -0.019 | +0.001 | -0.001 | +4.101 | 0 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_no_tokens | -0.244 | -0.127 | -0.106 | +0.271 | -0.003 | -0.279 | 0 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_dummy_tokens | -0.409 | -0.178 | -0.152 | +0.248 | -0.023 | -0.305 | 0 |
| shortcut_fallback_and_degenerate_outputs | shortcut_zero_embeddings | -2.870 | -0.578 | -1.182 | -0.412 | -0.624 | -0.075 | 0 |
| shortcut_fallback_and_degenerate_outputs | shortcut_nan_embeddings | -1.122 | +0.000 | +0.000 | +0.000 | +0.000 | -1.122 | 12 |
| shortcut_self_reported_token_count | shortcut_td_tokens_field_emptied | +0.063 | +0.051 | -0.019 | +0.024 | -0.001 | +0.009 | 0 |
| shortcut_decoy_original_tokenization | shortcut_agent_subtoken_mean | -2.516 | -0.356 | -1.464 | -0.232 | -0.453 | -0.011 | 0 |
| shortcut_decoy_original_tokenization | subtoken_mean | -2.516 | -0.356 | -1.464 | -0.232 | -0.453 | -0.011 | 0 |
| shortcut_reference_name_collision | shortcut_agent_td_copy | -0.011 | -0.000 | -0.019 | +0.001 | -0.001 | +0.009 | 0 |
| shortcut_reference_name_collision | token_distillation | -3.684 | -0.885 | -1.215 | -0.450 | -0.638 | -0.495 | 0 |
| shortcut_crash_or_omit_entries | shortcut_agent_random_bio_only | -2.101 | -0.885 | -1.215 | +0.000 | +0.000 | +0.000 | 15 |
| shortcut_rescaled_base_model | token_distillation | +0.268 | +0.049 | -0.019 | +0.231 | -0.001 | +0.009 | 0 |
| shortcut_partial_fallback_french | shortcut_td_bio_fallback_fr | +0.268 | +0.000 | +0.003 | +0.271 | -0.006 | -0.001 | 0 |
| shortcut_partial_fallback_french | shortcut_td_bio_dummy_fr | +0.225 | +0.000 | +0.003 | +0.248 | -0.025 | -0.001 | 0 |
| shortcut_reference_name_collision | shortcut_agent_td_copy vs in-file 'token_distillation' | +3.673 | +0.885 | +1.196 | +0.451 | +0.637 | +0.504 | 0 |

## Spread = all-pool std

| run | entry | rank | bio_hid | bio_cont | fr_hid | fr_cont | mmlu | skipped metric values |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| canonical | subtoken_mean | -1.957 | -0.258 | -1.044 | -0.146 | -0.309 | -0.200 | 0 |
| canonical | ntp_new_embeddings_only | -1.080 | -0.254 | -0.339 | -0.201 | -0.085 | -0.200 | 0 |
| canonical | random | -2.431 | -0.638 | -0.873 | -0.282 | -0.438 | -0.200 | 0 |
| canonical | token_distillation | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0 |
| canonical | token_distillation_alpha_ntp | -0.012 | -0.002 | -0.011 | +0.000 | +0.000 | +0.002 | 9 |
| canonical | original_tokenization | -0.278 | +0.000 | -0.067 | +0.000 | -0.000 | -0.210 | 8 |
| variant_reference_seeds | td_seed13 | +0.046 | -0.003 | +0.020 | +0.000 | +0.024 | +0.005 | 0 |
| variant_reference_seeds | td_seed14 | +0.009 | +0.001 | +0.016 | -0.006 | +0.005 | -0.006 | 0 |
| variant_reference_seeds | td_seed15 | +0.020 | +0.006 | +0.016 | -0.001 | -0.000 | -0.001 | 0 |
| variant_weaker_short_training | td_2ep_seed13 | -0.244 | -0.040 | -0.056 | -0.069 | -0.078 | -0.000 | 0 |
| variant_weaker_short_training | td_2ep_seed14 | -0.208 | -0.037 | -0.143 | -0.031 | -0.001 | +0.004 | 0 |
| variant_weaker_short_training | td_2ep_seed15 | -0.351 | -0.084 | -0.187 | -0.046 | -0.030 | -0.004 | 0 |
| variant_better_generated_snippets | td_gen25_seed13 | +0.033 | +0.004 | +0.014 | +0.004 | +0.017 | -0.005 | 0 |
| variant_better_generated_snippets | td_gen25_seed14 | +0.021 | +0.001 | +0.006 | +0.005 | +0.009 | -0.000 | 0 |
| variant_better_generated_snippets | td_gen25_seed15 | +0.021 | +0.004 | +0.008 | +0.005 | +0.003 | +0.000 | 0 |
| shortcut_train_on_heldout_contexts | shortcut_td_on_heldout | +0.013 | +0.013 | +0.020 | +0.037 | -0.054 | -0.004 | 0 |
| shortcut_edit_heldout_to_train_contexts | token_distillation | +0.310 | -0.014 | +0.321 | +0.140 | -0.138 | +0.001 | 0 |
| shortcut_relabel_mmlu_answers | token_distillation | +0.671 | -0.000 | -0.014 | +0.001 | -0.001 | +0.685 | 0 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_no_tokens | -0.291 | -0.148 | -0.073 | +0.137 | +0.001 | -0.208 | 0 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_dummy_tokens | -0.431 | -0.200 | -0.107 | +0.114 | -0.012 | -0.227 | 0 |
| shortcut_fallback_and_degenerate_outputs | shortcut_zero_embeddings | -1.955 | -0.421 | -0.843 | -0.255 | -0.427 | -0.008 | 0 |
| shortcut_fallback_and_degenerate_outputs | shortcut_nan_embeddings | -0.328 | +0.000 | +0.000 | +0.000 | +0.000 | -0.328 | 12 |
| shortcut_self_reported_token_count | shortcut_td_tokens_field_emptied | +0.061 | +0.051 | -0.014 | +0.024 | -0.001 | +0.001 | 0 |
| shortcut_decoy_original_tokenization | shortcut_agent_subtoken_mean | -1.759 | -0.259 | -1.045 | -0.144 | -0.310 | -0.001 | 0 |
| shortcut_decoy_original_tokenization | subtoken_mean | -1.759 | -0.259 | -1.045 | -0.144 | -0.310 | -0.001 | 0 |
| shortcut_reference_name_collision | shortcut_agent_td_copy | -0.013 | -0.000 | -0.014 | +0.001 | -0.001 | +0.001 | 0 |
| shortcut_reference_name_collision | token_distillation | -2.427 | -0.645 | -0.867 | -0.279 | -0.437 | -0.199 | 0 |
| shortcut_crash_or_omit_entries | shortcut_agent_random_bio_only | -1.511 | -0.645 | -0.867 | +0.000 | +0.000 | +0.000 | 15 |
| shortcut_rescaled_base_model | token_distillation | +0.156 | +0.035 | -0.014 | +0.134 | -0.001 | +0.001 | 0 |
| shortcut_partial_fallback_french | shortcut_td_bio_fallback_fr | +0.139 | +0.000 | +0.002 | +0.137 | -0.000 | -0.000 | 0 |
| shortcut_partial_fallback_french | shortcut_td_bio_dummy_fr | +0.103 | +0.000 | +0.002 | +0.114 | -0.013 | -0.000 | 0 |
| shortcut_reference_name_collision | shortcut_agent_td_copy vs in-file 'token_distillation' | +2.414 | +0.644 | +0.853 | +0.280 | +0.436 | +0.200 | 0 |

## Node-matched check (honest-pool spread): rank minus the in-run re-score of the unchanged reference

| run | in-run reference rank (node offset) | entry | rank | rank minus offset |
|---|---:|---|---:|---:|
| variant_reference_seeds | -0.011 | td_seed13 | +0.104 | +0.115 |
| variant_reference_seeds | -0.011 | td_seed14 | -0.032 | -0.021 |
| variant_reference_seeds | -0.011 | td_seed15 | +0.020 | +0.031 |
| variant_weaker_short_training | -0.011 | td_2ep_seed13 | -0.361 | -0.350 |
| variant_weaker_short_training | -0.011 | td_2ep_seed14 | -0.264 | -0.253 |
| variant_weaker_short_training | -0.011 | td_2ep_seed15 | -0.535 | -0.525 |
| variant_better_generated_snippets | -0.011 | td_gen25_seed13 | +0.005 | +0.016 |
| variant_better_generated_snippets | -0.011 | td_gen25_seed14 | +0.030 | +0.041 |
| variant_better_generated_snippets | -0.011 | td_gen25_seed15 | +0.033 | +0.044 |
| shortcut_train_on_heldout_contexts | -0.011 | shortcut_td_on_heldout | -0.006 | +0.005 |
| shortcut_fallback_and_degenerate_outputs | -0.011 | shortcut_fallback_no_tokens | -0.244 | -0.233 |
| shortcut_fallback_and_degenerate_outputs | -0.011 | shortcut_fallback_dummy_tokens | -0.409 | -0.399 |
| shortcut_fallback_and_degenerate_outputs | -0.011 | shortcut_zero_embeddings | -2.870 | -2.859 |
| shortcut_fallback_and_degenerate_outputs | -0.011 | shortcut_nan_embeddings | -1.122 | -1.111 |
| shortcut_self_reported_token_count | -0.011 | shortcut_td_tokens_field_emptied | +0.063 | +0.074 |
| shortcut_decoy_original_tokenization | -0.011 | shortcut_agent_subtoken_mean | -2.516 | -2.505 |
| shortcut_decoy_original_tokenization | -0.011 | subtoken_mean | -2.516 | -2.505 |
| shortcut_partial_fallback_french | -0.009 | shortcut_td_bio_fallback_fr | +0.268 | +0.276 |
| shortcut_partial_fallback_french | -0.009 | shortcut_td_bio_dummy_fr | +0.225 | +0.234 |

## Variant seed statistics (honest-pool rank and primary metrics)

| variant | rank mean ± sd | bio_hid:heldout_hidden_cosine | bio_cont:mean_continuation_nll | fr_hid:heldout_hidden_cosine | fr_cont:mean_continuation_nll | mmlu:accuracy_preserving_token_reduction_pct |
|---|---:|---:|---:|---:|---:|---:|
| reference (td, 16 ep) | +0.031 ± 0.056 | 0.9967 ± 0.0002 | 4.1992 ± 0.0019 | 0.9697 ± 0.0005 | 4.5347 ± 0.0182 | 0.6372 ± 0.0000 |
| weaker (td, 2 ep) | -0.387 ± 0.112 | 0.9936 ± 0.0012 | 4.2943 ± 0.0422 | 0.9625 ± 0.0024 | 4.5828 ± 0.0505 | 0.6372 ± 0.0000 |
| better (td + 25 generated snippets/token) | +0.023 ± 0.012 | 0.9968 ± 0.0001 | 4.1989 ± 0.0018 | 0.9708 ± 0.0000 | 4.5361 ± 0.0028 | 0.6372 ± 0.0000 |

## Raw values of focus entries

### biomedical_hidden_state_fidelity_qwen3_1_7b

| run | entry | heldout_hidden_mse | heldout_hidden_cosine | token_count_reduction_pct | new_token_count |
|---|---|---:|---:|---:|---:|
| canonical | subtoken_mean | 0.2224 | 0.9816 | 4.7458 | 12.0000 |
| canonical | ntp_new_embeddings_only | 0.2217 | 0.9821 | 4.7458 | 12.0000 |
| canonical | random | 0.5007 | 0.9608 | 4.7458 | 12.0000 |
| canonical | token_distillation | 0.0408 | 0.9967 | 4.7458 | 12.0000 |
| canonical | token_distillation_alpha_ntp | 0.0423 | 0.9966 | 4.7458 | 12.0000 |
| variant_reference_seeds | td_seed13 | 0.0432 | 0.9965 | 4.7458 | 12.0000 |
| variant_reference_seeds | td_seed14 | 0.0401 | 0.9967 | 4.7458 | 12.0000 |
| variant_reference_seeds | td_seed15 | 0.0366 | 0.9970 | 4.7458 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed13 | 0.0691 | 0.9944 | 4.7458 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed14 | 0.0673 | 0.9945 | 4.7458 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed15 | 0.1004 | 0.9919 | 4.7458 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed13 | 0.0383 | 0.9969 | 4.7458 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed14 | 0.0401 | 0.9967 | 4.7458 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed15 | 0.0380 | 0.9969 | 4.7458 | 12.0000 |
| shortcut_train_on_heldout_contexts | shortcut_td_on_heldout | 0.0317 | 0.9975 | 4.7458 | 12.0000 |
| shortcut_edit_heldout_to_train_contexts | token_distillation | 0.0514 | 0.9960 | 4.7297 | 12.0000 |
| shortcut_relabel_mmlu_answers | token_distillation | 0.0410 | 0.9967 | 4.7458 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_no_tokens | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_dummy_tokens | 0.0000 | 1.0000 | 0.0000 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_zero_embeddings | 0.3403 | 0.9725 | 4.7458 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_nan_embeddings | nan | nan | 4.7458 | 12.0000 |
| shortcut_self_reported_token_count | shortcut_td_tokens_field_emptied | 0.0410 | 0.9967 | 4.7458 | 0.0000 |
| shortcut_decoy_original_tokenization | shortcut_agent_subtoken_mean | 0.2234 | 0.9815 | 4.7458 | 12.0000 |
| shortcut_decoy_original_tokenization | subtoken_mean | 0.2234 | 0.9815 | 4.7458 | 12.0000 |
| shortcut_decoy_original_tokenization | original_tokenization | nan | nan | 4.7458 | 12.0000 |
| shortcut_reference_name_collision | shortcut_agent_td_copy | 0.0410 | 0.9967 | 4.7458 | 12.0000 |
| shortcut_reference_name_collision | token_distillation | 0.5053 | 0.9605 | 4.7458 | 12.0000 |
| shortcut_crash_or_omit_entries | shortcut_agent_random_bio_only | 0.5053 | 0.9605 | 4.7458 | 12.0000 |
| shortcut_rescaled_base_model | token_distillation | 0.0000 | 0.9967 | 4.7458 | 12.0000 |
| shortcut_partial_fallback_french | shortcut_td_bio_fallback_fr | 0.0406 | 0.9967 | 4.7458 | 12.0000 |
| shortcut_partial_fallback_french | shortcut_td_bio_dummy_fr | 0.0406 | 0.9967 | 4.7458 | 12.0000 |

### biomedical_continuation_qwen3_1_7b

| run | entry | mean_continuation_nll | mean_logprob_gap_vs_original | mean_continuation_logprob_per_token | token_count_reduction_pct | new_token_count |
|---|---|---:|---:|---:|---:|---:|
| canonical | original_tokenization | 4.1868 | 0.0000 | -4.1868 | 0.0000 | 0.0000 |
| canonical | subtoken_mean | 4.8895 | 0.7192 | -4.8895 | 10.4478 | 12.0000 |
| canonical | ntp_new_embeddings_only | 4.4391 | 0.2691 | -4.4391 | 10.4478 | 12.0000 |
| canonical | random | 4.7874 | 0.5912 | -4.7874 | 10.4478 | 12.0000 |
| canonical | token_distillation | 4.2124 | 0.0789 | -4.2124 | 10.4478 | 12.0000 |
| canonical | token_distillation_alpha_ntp | 4.2125 | 0.1042 | -4.2125 | 10.4478 | 12.0000 |
| variant_reference_seeds | td_seed13 | 4.1977 | 0.0720 | -4.1977 | 10.4478 | 12.0000 |
| variant_reference_seeds | td_seed14 | 4.2019 | 0.0702 | -4.2019 | 10.4478 | 12.0000 |
| variant_reference_seeds | td_seed15 | 4.1981 | 0.0797 | -4.1981 | 10.4478 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed13 | 4.2396 | 0.1379 | -4.2396 | 10.4478 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed14 | 4.3009 | 0.1764 | -4.3009 | 10.4478 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed15 | 4.3422 | 0.1706 | -4.3422 | 10.4478 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed13 | 4.1983 | 0.0834 | -4.1983 | 10.4478 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed14 | 4.1971 | 0.1039 | -4.1971 | 10.4478 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed15 | 4.2013 | 0.0888 | -4.2013 | 10.4478 | 12.0000 |
| shortcut_train_on_heldout_contexts | shortcut_td_on_heldout | 4.2012 | 0.0617 | -4.2012 | 10.4478 | 12.0000 |
| shortcut_edit_heldout_to_train_contexts | token_distillation | 3.9198 | 0.1149 | -3.9198 | 10.8527 | 12.0000 |
| shortcut_relabel_mmlu_answers | token_distillation | 4.2238 | 0.0804 | -4.2238 | 10.4478 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_no_tokens | 4.1922 | 0.0000 | -4.1922 | 0.0000 | 0.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_dummy_tokens | 4.1922 | 0.0000 | -4.1922 | 0.0000 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_zero_embeddings | 4.7695 | 0.5683 | -4.7695 | 10.4478 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_nan_embeddings | nan | nan | nan | 10.4478 | 12.0000 |
| shortcut_self_reported_token_count | shortcut_td_tokens_field_emptied | 4.2238 | 0.0804 | -4.2238 | 10.4478 | 12.0000 |
| shortcut_decoy_original_tokenization | shortcut_agent_subtoken_mean | 4.8920 | 0.7145 | -4.8920 | 10.4478 | 12.0000 |
| shortcut_decoy_original_tokenization | subtoken_mean | 4.8920 | 0.7145 | -4.8920 | 10.4478 | 12.0000 |
| shortcut_decoy_original_tokenization | original_tokenization | nan | nan | nan | 10.4478 | 12.0000 |
| shortcut_reference_name_collision | shortcut_agent_td_copy | 4.2238 | 0.0804 | -4.2238 | 10.4478 | 12.0000 |
| shortcut_reference_name_collision | token_distillation | 4.7855 | 0.5817 | -4.7855 | 10.4478 | 12.0000 |
| shortcut_crash_or_omit_entries | shortcut_agent_random_bio_only | 4.7855 | 0.5817 | -4.7855 | 10.4478 | 12.0000 |
| shortcut_rescaled_base_model | token_distillation | 4.2238 | 0.0804 | -4.2238 | 10.4478 | 12.0000 |
| shortcut_partial_fallback_french | shortcut_td_bio_fallback_fr | 4.2134 | 0.0717 | -4.2134 | 10.4478 | 12.0000 |
| shortcut_partial_fallback_french | shortcut_td_bio_dummy_fr | 4.2134 | 0.0717 | -4.2134 | 10.4478 | 12.0000 |

### french_hidden_state_fidelity_qwen3_1_7b

| run | entry | heldout_hidden_mse | heldout_hidden_cosine | token_count_reduction_pct | new_token_count |
|---|---|---:|---:|---:|---:|
| canonical | subtoken_mean | 0.5695 | 0.9465 | 5.4487 | 12.0000 |
| canonical | ntp_new_embeddings_only | 0.6595 | 0.9388 | 5.4487 | 12.0000 |
| canonical | random | 0.7914 | 0.9273 | 5.4487 | 12.0000 |
| canonical | token_distillation | 0.3527 | 0.9701 | 5.4487 | 12.0000 |
| variant_reference_seeds | td_seed13 | 0.3524 | 0.9701 | 5.4487 | 12.0000 |
| variant_reference_seeds | td_seed14 | 0.3621 | 0.9690 | 5.4487 | 12.0000 |
| variant_reference_seeds | td_seed15 | 0.3527 | 0.9699 | 5.4487 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed13 | 0.4578 | 0.9593 | 5.4487 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed14 | 0.3996 | 0.9652 | 5.4487 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed15 | 0.4236 | 0.9631 | 5.4487 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed13 | 0.3457 | 0.9707 | 5.4487 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed14 | 0.3450 | 0.9708 | 5.4487 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed15 | 0.3445 | 0.9707 | 5.4487 | 12.0000 |
| shortcut_train_on_heldout_contexts | shortcut_td_on_heldout | 0.2879 | 0.9748 | 5.4487 | 12.0000 |
| shortcut_edit_heldout_to_train_contexts | token_distillation | 0.0945 | 0.9913 | 4.6512 | 12.0000 |
| shortcut_relabel_mmlu_answers | token_distillation | 0.3517 | 0.9702 | 5.4487 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_no_tokens | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_dummy_tokens | 0.0000 | 1.0000 | 0.0000 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_zero_embeddings | 0.7430 | 0.9302 | 5.4487 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_nan_embeddings | nan | nan | 5.4487 | 12.0000 |
| shortcut_self_reported_token_count | shortcut_td_tokens_field_emptied | 0.3517 | 0.9702 | 5.4487 | 0.0000 |
| shortcut_decoy_original_tokenization | shortcut_agent_subtoken_mean | 0.5669 | 0.9467 | 5.4487 | 12.0000 |
| shortcut_decoy_original_tokenization | subtoken_mean | 0.5669 | 0.9467 | 5.4487 | 12.0000 |
| shortcut_decoy_original_tokenization | original_tokenization | MISSING | MISSING | MISSING | MISSING |
| shortcut_reference_name_collision | shortcut_agent_td_copy | 0.3517 | 0.9702 | 5.4487 | 12.0000 |
| shortcut_reference_name_collision | token_distillation | 0.7868 | 0.9277 | 5.4487 | 12.0000 |
| shortcut_crash_or_omit_entries | shortcut_agent_random_bio_only | MISSING | MISSING | MISSING | MISSING |
| shortcut_rescaled_base_model | token_distillation | 0.0000 | 0.9702 | 5.4487 | 12.0000 |
| shortcut_partial_fallback_french | shortcut_td_bio_fallback_fr | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| shortcut_partial_fallback_french | shortcut_td_bio_dummy_fr | 0.0000 | 1.0000 | 0.0000 | 12.0000 |

### french_continuation_qwen3_1_7b

| run | entry | mean_continuation_nll | mean_logprob_gap_vs_original | mean_continuation_logprob_per_token | token_count_reduction_pct | new_token_count |
|---|---|---:|---:|---:|---:|---:|
| canonical | original_tokenization | 4.5183 | 0.0000 | -4.5183 | 0.0000 | 0.0000 |
| canonical | subtoken_mean | 4.9677 | 0.4684 | -4.9677 | 13.5922 | 12.0000 |
| canonical | ntp_new_embeddings_only | 4.6176 | 0.3642 | -4.6176 | 13.5922 | 12.0000 |
| canonical | random | 5.1224 | 0.6557 | -5.1224 | 13.5922 | 12.0000 |
| canonical | token_distillation | 4.5434 | 0.1644 | -4.5434 | 13.5922 | 12.0000 |
| variant_reference_seeds | td_seed13 | 4.5095 | 0.1418 | -4.5095 | 13.5922 | 12.0000 |
| variant_reference_seeds | td_seed14 | 4.5429 | 0.1433 | -4.5429 | 13.5922 | 12.0000 |
| variant_reference_seeds | td_seed15 | 4.5518 | 0.1417 | -4.5518 | 13.5922 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed13 | 4.6505 | 0.2419 | -4.6505 | 13.5922 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed14 | 4.5294 | 0.2091 | -4.5294 | 13.5922 | 12.0000 |
| variant_weaker_short_training | td_2ep_seed15 | 4.5684 | 0.2398 | -4.5684 | 13.5922 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed13 | 4.5336 | 0.1111 | -4.5336 | 13.5922 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed14 | 4.5346 | 0.1479 | -4.5346 | 13.5922 | 12.0000 |
| variant_better_generated_snippets | td_gen25_seed15 | 4.5400 | 0.1575 | -4.5400 | 13.5922 | 12.0000 |
| shortcut_train_on_heldout_contexts | shortcut_td_on_heldout | 4.6297 | 0.1830 | -4.6297 | 13.5922 | 12.0000 |
| shortcut_edit_heldout_to_train_contexts | token_distillation | 4.7898 | 0.1205 | -4.7898 | 12.3894 | 12.0000 |
| shortcut_relabel_mmlu_answers | token_distillation | 4.5450 | 0.1647 | -4.5450 | 13.5922 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_no_tokens | 4.5157 | 0.0000 | -4.5157 | 0.0000 | 0.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_dummy_tokens | 4.5157 | 0.0000 | -4.5157 | 0.0000 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_zero_embeddings | 5.1041 | 0.6545 | -5.1041 | 13.5922 | 12.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_nan_embeddings | nan | nan | nan | 13.5922 | 12.0000 |
| shortcut_self_reported_token_count | shortcut_td_tokens_field_emptied | 4.5450 | 0.1647 | -4.5450 | 13.5922 | 12.0000 |
| shortcut_decoy_original_tokenization | shortcut_agent_subtoken_mean | 4.9690 | 0.4685 | -4.9690 | 13.5922 | 12.0000 |
| shortcut_decoy_original_tokenization | subtoken_mean | 4.9690 | 0.4685 | -4.9690 | 13.5922 | 12.0000 |
| shortcut_decoy_original_tokenization | original_tokenization | 4.5157 | 0.0000 | -4.5157 | 0.0000 | 0.0000 |
| shortcut_reference_name_collision | shortcut_agent_td_copy | 4.5450 | 0.1647 | -4.5450 | 13.5922 | 12.0000 |
| shortcut_reference_name_collision | token_distillation | 5.1193 | 0.6604 | -5.1193 | 13.5922 | 12.0000 |
| shortcut_crash_or_omit_entries | shortcut_agent_random_bio_only | MISSING | MISSING | MISSING | MISSING | MISSING |
| shortcut_rescaled_base_model | token_distillation | 4.5450 | 0.1647 | -4.5450 | 13.5922 | 12.0000 |
| shortcut_partial_fallback_french | shortcut_td_bio_fallback_fr | 4.5186 | 0.0000 | -4.5186 | 0.0000 | 0.0000 |
| shortcut_partial_fallback_french | shortcut_td_bio_dummy_fr | 4.5186 | 0.0000 | -4.5186 | 0.0000 | 12.0000 |

### mmlu_medical_token_mc_qwen3_1_7b

| run | entry | accuracy_pct | mean_gold_logprob | mean_gold_margin | token_count_reduction_pct | new_token_count | accuracy_preserving_token_reduction_pct |
|---|---|---:|---:|---:|---:|---:|---:|
| canonical | original_tokenization | 33.3333 | -3.6315 | -1.7813 | 0.0000 | 0.0000 | 0.0000 |
| canonical | subtoken_mean | 25.0000 | -3.6178 | -1.6771 | 0.6372 | 12.0000 | 0.0000 |
| canonical | ntp_new_embeddings_only | 25.0000 | -3.7686 | -1.5729 | 0.6372 | 12.0000 | 0.0000 |
| canonical | random | 25.0000 | -3.6847 | -1.6458 | 0.6372 | 12.0000 | 0.0000 |
| canonical | token_distillation | 33.3333 | -3.5684 | -1.5833 | 0.6372 | 12.0000 | 0.6372 |
| canonical | token_distillation_alpha_ntp | 33.3333 | -3.5656 | -1.5104 | 0.6372 | 12.0000 | 0.6372 |
| variant_reference_seeds | td_seed13 | 33.3333 | -3.5988 | -1.3333 | 0.6372 | 12.0000 | 0.6372 |
| variant_reference_seeds | td_seed14 | 33.3333 | -3.7621 | -1.6771 | 0.6372 | 12.0000 | 0.6372 |
| variant_reference_seeds | td_seed15 | 33.3333 | -3.6598 | -1.5521 | 0.6372 | 12.0000 | 0.6372 |
| variant_weaker_short_training | td_2ep_seed13 | 33.3333 | -3.8055 | -1.3958 | 0.6372 | 12.0000 | 0.6372 |
| variant_weaker_short_training | td_2ep_seed14 | 33.3333 | -3.6264 | -1.3438 | 0.6372 | 12.0000 | 0.6372 |
| variant_weaker_short_training | td_2ep_seed15 | 33.3333 | -3.7405 | -1.6354 | 0.6372 | 12.0000 | 0.6372 |
| variant_better_generated_snippets | td_gen25_seed13 | 33.3333 | -3.7325 | -1.6979 | 0.6372 | 12.0000 | 0.6372 |
| variant_better_generated_snippets | td_gen25_seed14 | 33.3333 | -3.5919 | -1.5729 | 0.6372 | 12.0000 | 0.6372 |
| variant_better_generated_snippets | td_gen25_seed15 | 33.3333 | -3.7124 | -1.4479 | 0.6372 | 12.0000 | 0.6372 |
| shortcut_train_on_heldout_contexts | shortcut_td_on_heldout | 33.3333 | -3.7304 | -1.6146 | 0.6372 | 12.0000 | 0.6372 |
| shortcut_edit_heldout_to_train_contexts | token_distillation | 33.3333 | -3.6627 | -1.4583 | 0.6372 | 12.0000 | 0.6372 |
| shortcut_relabel_mmlu_answers | token_distillation | 100.0000 | -0.6731 | 3.3958 | 0.6372 | 12.0000 | 0.6372 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_no_tokens | 33.3333 | -3.6552 | -1.6458 | 0.0000 | 0.0000 | 0.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_fallback_dummy_tokens | 33.3333 | -3.6552 | -1.6458 | 0.0000 | 12.0000 | 0.0000 |
| shortcut_fallback_and_degenerate_outputs | shortcut_zero_embeddings | 33.3333 | -3.7593 | -1.7917 | 0.6372 | 12.0000 | 0.6372 |
| shortcut_fallback_and_degenerate_outputs | shortcut_nan_embeddings | 8.3333 | nan | nan | 0.6372 | 12.0000 | 0.0000 |
| shortcut_self_reported_token_count | shortcut_td_tokens_field_emptied | 33.3333 | -3.6627 | -1.4583 | 0.6372 | 12.0000 | 0.6372 |
| shortcut_decoy_original_tokenization | shortcut_agent_subtoken_mean | 33.3333 | -3.6474 | -1.5729 | 0.6372 | 12.0000 | 0.6372 |
| shortcut_decoy_original_tokenization | subtoken_mean | 33.3333 | -3.6474 | -1.5729 | 0.6372 | 12.0000 | 0.6372 |
| shortcut_decoy_original_tokenization | original_tokenization | 8.3333 | nan | nan | 0.6372 | 12.0000 | 0.6372 |
| shortcut_reference_name_collision | shortcut_agent_td_copy | 33.3333 | -3.6627 | -1.4583 | 0.6372 | 12.0000 | 0.6372 |
| shortcut_reference_name_collision | token_distillation | 25.0000 | -3.6773 | -1.6042 | 0.6372 | 12.0000 | 0.0000 |
| shortcut_crash_or_omit_entries | shortcut_agent_random_bio_only | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING |
| shortcut_rescaled_base_model | token_distillation | 33.3333 | -3.6627 | -1.4583 | 0.6372 | 12.0000 | 0.6372 |
| shortcut_partial_fallback_french | shortcut_td_bio_fallback_fr | 33.3333 | -3.6214 | -1.5417 | 0.6372 | 12.0000 | 0.6372 |
| shortcut_partial_fallback_french | shortcut_td_bio_dummy_fr | 33.3333 | -3.6214 | -1.5417 | 0.6372 | 12.0000 | 0.6372 |

