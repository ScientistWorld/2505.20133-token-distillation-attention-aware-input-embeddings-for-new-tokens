# Research Direction

## Research Problem

This benchmark concerns post-hoc vocabulary adaptation for pretrained causal language models. The goal is to add useful whole-word tokens after pretraining while preserving the model behavior induced by the original subtokenization.

## Core Contribution Scope

Future work should improve how new token embeddings are initialized or optimized for a frozen model. Valid directions include alternative distillation targets, layer choices, context selection, objective combinations, schedules, or regularization for the added embeddings.

## Out of Bounds

- Fine-tuning all transformer weights for the existing experiment names.
- Replacing the base model for an existing experiment name.
- Training a separate predictor whose only purpose is to mimic evaluator outputs.
- Changing the held-out evaluation data, target-token list, or tokenizer fallback behavior to improve scores.
- Switching to an unrelated paradigm such as retrieval augmentation or answer calibration that does not address added-token embedding adaptation.
