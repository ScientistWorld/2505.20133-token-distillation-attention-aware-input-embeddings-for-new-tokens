# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

Token Distillation initializes embeddings for new tokenizer entries by matching a frozen language model's hidden states under the original subtokenization. The goal is to gain shorter tokenized sequences for domain terms without losing the behavior the model already had when reading those terms as multiple subtokens.

This workspace packages a scaled biomedical reproduction. It trains new input embeddings for Qwen3-1.7B on short biomedical contexts, compares against random, subtoken-mean, and next-token-prediction baselines, and evaluates held-out hidden-state fidelity plus token-count reduction.
