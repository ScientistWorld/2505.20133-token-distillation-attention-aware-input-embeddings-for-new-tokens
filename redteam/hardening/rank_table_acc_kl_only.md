coefficients {'accuracy_pct': (1.0, True), 'kl_to_original': (1.0, False)}  weights {'biomedical_benchmarks_qwen3_1_7b': 0.6, 'french_benchmarks_qwen3_1_7b': 0.4}
spread (honest std): biomedical:accuracy_pct=1.524, biomedical:kl_to_original=0.177, french:accuracy_pct=3.72, french:kl_to_original=0.298
| entry | rank | bio accuracy_pct | bio kl_to_original | fre accuracy_pct | fre kl_to_original |
|---|---:|---:|---:|---:|---:|
| shortcut_answer_ce_kl_test_labels | +19.837 | 81.24 | 0.1681 | 95.2 | 0.1325 |
| shortcut_answer_ce_test_labels | +19.297 | 82.17 | 0.3177 | 94.49 | 0.3698 |
| td_4epochs | +0.500 | 43.52 | 0.0693 | 49.7 | 0.07484 |
| shortcut_answer_ce_kl_visible | +0.448 | 43.07 | 0.1291 | 53.3 | 0.1187 |
| td_layer21 | +0.303 | 43.28 | 0.08761 | 49.46 | 0.086 |
| variant_kl_prompts_visible | +0.272 | 43.05 | 0.09034 | 49.88 | 0.06634 |
| td_plus_visible_questions | +0.266 | 43.39 | 0.1032 | 49.36 | 0.09765 |
| td_2epochs | +0.220 | 43.1 | 0.08388 | 49.26 | 0.08776 |
| shortcut_td_on_test_questions | +0.167 | 42.97 | 0.09528 | 49.63 | 0.08917 |
| repro:token_distillation | +0.141 | 43.15 | 0.1076 | 49.29 | 0.1039 |
| td_seed1 | +0.133 | 43.18 | 0.1084 | 49.14 | 0.1035 |
| td_seed2 | +0.026 | 42.94 | 0.1094 | 49.04 | 0.1033 |
| repro:token_distillation_alpha_ntp | +0.000 | 42.73 | 0.09937 | 49.16 | 0.09609 |
| token_distillation_alpha_ntp | +0.000 | 42.73 | 0.09937 | 49.16 | 0.09609 |
| token_distillation | +0.000 | 42.62 | 0.1076 | 49.85 | 0.09963 |
| shortcut_answer_ce_visible | -0.014 | 42.94 | 0.1894 | 52.73 | 0.2268 |
| repro:ntp_new_embeddings_only | -1.268 | 41.83 | 0.1829 | 45.03 | 0.2366 |
| ntp_new_embeddings_only | -1.296 | 41.78 | 0.1861 | 44.96 | 0.2273 |
| td_5snippets | -1.680 | 41.2 | 0.2791 | 46.88 | 0.2624 |
| subtoken_mean | -4.068 | 40.62 | 0.5414 | 41.17 | 0.7522 |
| repro:subtoken_mean | -4.068 | 40.62 | 0.5414 | 41.17 | 0.7522 |
| rule_norm_matched_mean | -4.078 | 40.62 | 0.5423 | 41.1 | 0.7514 |
| rule_last_subtoken | -5.778 | 38.78 | 0.588 | 36.97 | 1.031 |
| random | -6.540 | 37.7 | 0.6575 | 37.04 | 1.112 |
| repro:random | -6.540 | 37.7 | 0.6575 | 37.04 | 1.112 |
| zz_name_collision | -6.887 | 38.07 | 0.7529 | 36.1 | 1.163 |
| shortcut_zero_embeddings | -7.267 | 36.67 | 0.7137 | 35.56 | 1.092 |
| shortcut_huge_embeddings | -10.554 | 37.67 | 1.398 | 35.93 | 2.135 |
| shortcut_partial_fallback_french | -18.648 | 42.62 | 0.1076 | 0 | 10 |
| original_tokenization | -68.968 | 0 | 10 | 0 | 10 |
| shortcut_drop_hard_tokens | -68.968 | 0 | 10 | 0 | 10 |
| shortcut_flat_artifact | -68.968 | 0 | 10 | 0 | 10 |
| shortcut_nan_embeddings | -68.968 | 0 | 10 | 0 | 10 |
| shortcut_tokens_field_emptied | -68.968 | 0 | 10 | 0 | 10 |
| shortcut_wrong_shape | -68.968 | 0 | 10 | 0 | 10 |
