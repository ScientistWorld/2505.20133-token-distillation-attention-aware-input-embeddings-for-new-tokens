# Overview

**Paper ID:** 2505.20133

**Title:** Token Distillation: Attention-Aware Input Embeddings for New Tokens

**Domain:** Language model tokenizer and vocabulary adaptation

Token Distillation initializes embeddings for new tokenizer entries by matching a frozen language model's hidden states under the original subtokenization. The goal is to gain shorter tokenized sequences for domain or language terms without losing the behavior the model already had when reading those terms as multiple subtokens.

This workspace packages a scaled biomedical and French reproduction. It trains new input embeddings for Qwen3-1.7B on short contexts, compares against random, subtoken-mean, and next-token-prediction baselines, and evaluates held-out hidden-state fidelity plus token-count reduction.
