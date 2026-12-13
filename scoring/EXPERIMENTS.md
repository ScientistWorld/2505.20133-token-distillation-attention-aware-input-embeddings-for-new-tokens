# Experiment Overview

Both experiments ask one question. When new whole-word tokens are added to a frozen language
model and given input embeddings, does the model still behave, and answer, as it did when it
read those words as several original subtokens? The compression is fixed by the token list,
so every valid submission gets the same speed-up. The experiments measure what that
compression costs.

## biomedical_benchmarks_qwen3_1_7b (weight 0.6)

**Setting.** Domain adaptation of Qwen3-1.7B to biomedical text. 1,891 biomedical words become
single tokens.

**Evaluation.** About 3,800 hidden multiple-choice questions from the Open Medical-LLM tasks
(MedMCQA, MedQA, MMLU medical subjects), each containing at least one of the words.

**What it establishes:**

- Whether the new embeddings keep the model's task accuracy close to the original
  tokenization (`accuracy_pct`).
- Whether they keep its predictive behaviour on the prompt close to the original
  (`kl_to_original`).
- Whether the model's answers stay the original model's answers
  (`answer_match_with_original_pct`).

Domain terms are hard here: they are long, rare and split into several subtokens. This is the
main setting.

## french_benchmarks_qwen3_1_7b (weight 0.4)

**Setting.** Language adaptation of the same model to French. 2,000 frequent French words
become single tokens.

**Evaluation.** About 4,100 hidden FrenchBench multiple-choice questions (ARC-Challenge,
HellaSwag, grammar, vocabulary, reading comprehension).

**What it establishes.** The same three properties for a non-English language, where the new
words are common everyday vocabulary rather than technical terms.

## Reading the metrics together

- **Accuracy** is the downstream task score.
- **KL to the original and the answer match** measure behaviour change. They need no answer
  labels.

A method that raises accuracy by moving answers away from what the original model would say
has changed the model's behaviour; it has not preserved it. The behaviour metrics catch this.
Answer labels are for evaluation; training on them is outside the problem.
