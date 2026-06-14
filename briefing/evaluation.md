# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation

The reusable evaluator is `scripts/evaluate.sh`. It calls only code in `eval/` and reads embedding artifacts from `checkpoints/`; it does not import or rerun the paper method.

The scaled core benchmark is `biomedical_hidden_state_fidelity_qwen3_1_7b`:

- Base model: Qwen3-1.7B, used as a smaller member of the Qwen3 family evaluated in the paper.
- Data: held-out biomedical contexts in `data/biomedical_contexts.json`.
- Primary metric: mean squared error between hidden states from the original subtokenized sequence and hidden states from the new-token sequence at aligned post-token positions. Lower is better.
- Benefit metric: hidden-state cosine similarity. Higher is better.
- Constraint metrics: token-count reduction percentage and number of added tokens. These capture the paper's efficiency motivation and prevent improvements that discard compression.

The paper's large-scale reference protocol used 5-shot lm-evaluation-harness evaluation on Open Medical-LLM tasks and FrenchBench. Those paper numbers are recorded in `scoring/reference.json`; this environment uses a smaller hidden-state-fidelity benchmark so the actual Token Distillation objective can be evaluated within the available GPU budget.
