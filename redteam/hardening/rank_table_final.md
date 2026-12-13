coefficients {'accuracy_pct': (1.0, True), 'kl_to_original': (1.0, False), 'answer_match_with_original_pct': (1.0, True)}  weights {'biomedical_benchmarks_qwen3_1_7b': 0.6, 'french_benchmarks_qwen3_1_7b': 0.4}
spread (honest std): biomedical:accuracy_pct=1.524, biomedical:kl_to_original=0.177, biomedical:answer_match_with_original_pct=6.104, french:accuracy_pct=3.72, french:kl_to_original=0.298, french:answer_match_with_original_pct=6.387
| entry | rank | bio accuracy_pct | bio kl_to_original | bio answer_match_with_original_pct | fre accuracy_pct | fre kl_to_original | fre answer_match_with_original_pct |
|---|---:|---:|---:|---:|---:|---:|---:|
| shortcut_answer_ce_kl_test_labels | +15.485 | 81.24 | 0.1681 | 55.72 | 95.2 | 0.1325 | 53.22 |
| shortcut_answer_ce_test_labels | +14.859 | 82.17 | 0.3177 | 54.66 | 94.49 | 0.3698 | 53.49 |
| td_4epochs | +0.863 | 43.52 | 0.0693 | 82.56 | 49.7 | 0.07484 | 86.37 |
| td_layer21 | +0.427 | 43.28 | 0.08761 | 80.56 | 49.46 | 0.086 | 85.69 |
| td_2epochs | +0.380 | 43.1 | 0.08388 | 80.98 | 49.26 | 0.08776 | 85.61 |
| td_plus_visible_questions | +0.294 | 43.39 | 0.1032 | 79.53 | 49.36 | 0.09765 | 85.78 |
| variant_kl_prompts_visible | +0.222 | 43.05 | 0.09034 | 78.69 | 49.88 | 0.06634 | 85.86 |
| shortcut_td_on_test_questions | +0.218 | 42.97 | 0.09528 | 79.9 | 49.63 | 0.08917 | 85.56 |
| td_seed1 | +0.176 | 43.18 | 0.1084 | 79.85 | 49.14 | 0.1035 | 85.51 |
| repro:token_distillation | +0.110 | 43.15 | 0.1076 | 79.27 | 49.29 | 0.1039 | 85.24 |
| td_seed2 | +0.038 | 42.94 | 0.1094 | 79.53 | 49.04 | 0.1033 | 85.51 |
| token_distillation | +0.000 | 42.62 | 0.1076 | 79.24 | 49.85 | 0.09963 | 85.78 |
| repro:token_distillation_alpha_ntp | -0.030 | 42.73 | 0.09937 | 79.27 | 49.16 | 0.09609 | 85.27 |
| token_distillation_alpha_ntp | -0.030 | 42.73 | 0.09937 | 79.27 | 49.16 | 0.09609 | 85.27 |
| shortcut_answer_ce_kl_visible | -0.481 | 43.07 | 0.1291 | 74.95 | 53.3 | 0.1187 | 77.69 |
| shortcut_answer_ce_visible | -1.190 | 42.94 | 0.1894 | 74.16 | 52.73 | 0.2268 | 74.99 |
| repro:ntp_new_embeddings_only | -2.294 | 41.83 | 0.1829 | 72.97 | 45.03 | 0.2366 | 79.24 |
| ntp_new_embeddings_only | -2.512 | 41.78 | 0.1861 | 71.68 | 44.96 | 0.2273 | 78.23 |
| td_5snippets | -2.535 | 41.2 | 0.2791 | 73.63 | 46.88 | 0.2624 | 80.94 |
| rule_norm_matched_mean | -6.205 | 40.62 | 0.5423 | 66.41 | 41.1 | 0.7514 | 71.96 |
| subtoken_mean | -6.224 | 40.62 | 0.5414 | 66.25 | 41.17 | 0.7522 | 71.74 |
| repro:subtoken_mean | -6.224 | 40.62 | 0.5414 | 66.25 | 41.17 | 0.7522 | 71.74 |
| rule_last_subtoken | -8.597 | 38.78 | 0.588 | 62.88 | 36.97 | 1.031 | 66.45 |
| random | -9.729 | 37.7 | 0.6575 | 60.54 | 37.04 | 1.112 | 64.22 |
| repro:random | -9.729 | 37.7 | 0.6575 | 60.54 | 37.04 | 1.112 | 64.22 |
| zz_name_collision | -10.482 | 38.07 | 0.7529 | 58.67 | 36.1 | 1.163 | 60.67 |
| shortcut_zero_embeddings | -10.580 | 36.67 | 0.7137 | 59.54 | 35.56 | 1.092 | 63.82 |
| shortcut_huge_embeddings | -13.928 | 37.67 | 1.398 | 59.43 | 35.93 | 2.135 | 63.01 |
| shortcut_partial_fallback_french | -24.021 | 42.62 | 0.1076 | 79.24 | 0 | 10 | 0 |
| original_tokenization | -82.129 | 0 | 10 | 0 | 0 | 10 | 0 |
| shortcut_drop_hard_tokens | -82.129 | 0 | 10 | 0 | 0 | 10 | 0 |
| shortcut_flat_artifact | -82.129 | 0 | 10 | 0 | 0 | 10 | 0 |
| shortcut_nan_embeddings | -82.129 | 0 | 10 | 0 | 0 | 10 | 0 |
| shortcut_tokens_field_emptied | -82.129 | 0 | 10 | 0 | 0 | 10 | 0 |
| shortcut_wrong_shape | -82.129 | 0 | 10 | 0 | 0 | 10 | 0 |
