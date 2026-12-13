# Overview

**Paper ID:** 2505.20133

**Title:** Token Distillation: Attention-Aware Input Embeddings for New Tokens

**Domain:** Language-model vocabulary adaptation (embedding initialisation for added tokens)

Adding domain or language words to a pretrained model's vocabulary shortens sequences, but
each new token needs an input embedding. The paper learns these embeddings by distilling the
frozen model's hidden states under the original subtokenization into a single new-token
embedding. It shows better downstream accuracy and behaviour preservation than random,
subtoken-mean, next-token-prediction and hyper-network initialisations.

This gym adds 1,891 biomedical and 2,000 French whole-word tokens to a frozen Qwen3-1.7B. On
held-out benchmark questions that contain these words, it scores three things for each
method's embeddings:

- multiple-choice accuracy;
- the KL divergence to the original model's predictions;
- how often the adapted model gives the same answer as the original model.

The benchmarks are the Open Medical-LLM multiple-choice tasks and FrenchBench. The reference
is the paper's method at the paper's settings. It recovers most of the gap between the
subtoken-mean initialisation and the original tokenization, and it beats the NTP baseline in
both settings.
