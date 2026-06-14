# Progress

## What Works

- Paper analysis completed for Token Distillation.
- Implemented the paper's core algorithm: frozen transformer, added tokenizer entries, trainable new input embeddings, and MSE distillation against original-tokenization hidden states.
- Added random, subtoken-mean, and NTP embedding baselines.
- Added independent evaluator for held-out hidden-state fidelity and token-count reduction.

## Results

- No reproduced GPU results yet. The latest job initialized CUDA and wrote mean/random baseline artifacts, but failed before NTP and Token Distillation completed.
- Paper Table 1 reports biomedical macro-average accuracy: subtoken mean 60.8, NTP new embeddings only 63.0, Token Distillation 64.6.
- Paper Table 4 reports Qwen3-8B French compression: subtoken mean 69.2 at 20% fewer tokens, NTP 79.1 at 20% fewer tokens, Token Distillation 81.5 at 20% fewer tokens.

## Remaining

- Run the reproduction job on a GPU node.
- Inspect `scoring/scores.json` and compare Token Distillation against baselines.
- If the method does not beat simple baselines on held-out fidelity, tune learning rate/epochs and resubmit.

## Issues

- Full paper-scale medical QA evaluation is too large for the first pass. The initial gym uses a scaled hidden-state-fidelity benchmark that directly evaluates the paper's optimization target.
- Job `a87f5701-42e` failed before model execution because direct script execution did not include `/home/user` on `sys.path`, causing `ModuleNotFoundError: No module named 'data'`. Fixed by inserting the workspace root in Python entrypoints and exporting `PYTHONPATH` in scripts.
- Job `e7771bed-863` loaded the model and created mean/random baseline artifacts, then failed in NTP preprocessing because target-token span lookup was case-sensitive for capitalized contexts. Fixed method and evaluator span matching to be case-insensitive while preserving original character offsets.
- Job `b4a01b07-34e` got past span matching and failed during NTP backpropagation because leading-space added-token entries were not present in the student tokenization, leaving the loss disconnected from the trainable embeddings. Fixed tokenizer entries to use stripped single-word surfaces, saved those surfaces in artifacts, and normalized capitalized target occurrences in the tracked benchmark.

## Deviations from Paper

- Model scale: paper uses 3B-8B models; this reproduction uses Qwen3-1.7B from the same broader model family as the paper's Qwen3-8B experiment because it is already available locally and fits the budget.
- Token scale: paper uses thousands of tokens; this reproduction uses 12 biomedical whole-word tokens to keep the first experiment short.
- Data scale: paper retrieves from large PubMed/FineWeb samples; this reproduction uses tracked biomedical contexts with held-out examples.
- Evaluation scale: paper reports downstream QA accuracy and LLM judge scores; this reproduction first evaluates held-out hidden-state fidelity, which is the direct Token Distillation objective, plus token-count reduction.
