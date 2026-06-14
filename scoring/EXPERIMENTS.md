# Experiment Overview

## mmlu_medical_token_mc_qwen3_1_7b

This experiment tests whether the adapted vocabulary preserves downstream medical multiple-choice answering on questions that contain the benchmark biomedical terms. It is a compact task-level check of the paper's central claim: new whole-word tokens should reduce tokenization cost without damaging the model's answer behavior.

The experiment is scaled down from the paper's full Open Medical-LLM evaluation so it can run as part of this reusable gym.

## biomedical_hidden_state_fidelity_qwen3_1_7b

This experiment checks whether added biomedical tokens can shorten tokenized inputs while preserving the frozen model's behavior on held-out contexts. It compares the proposed initialization against simple baselines using the same token list and model.

The experiment is a proxy for the paper's downstream biomedical evaluations because it measures whether the model state after the new tokens remains close to the state induced by the original subtokenization.

## french_hidden_state_fidelity_qwen3_1_7b

This experiment checks whether added French medical and clinical terms can shorten tokenized inputs while preserving the frozen model's behavior on held-out French contexts. It tests the same vocabulary-adaptation claim under a language setting related to the paper's compression experiments.

The experiment is intentionally compact and uses tracked contexts so future agents can iterate quickly while still preserving a non-English evaluation surface.
