# Evaluation

The reusable evaluator is `scripts/evaluate.sh`. It calls only code in `eval/` and reads embedding artifacts from `checkpoints/`; it does not import or rerun the paper method.

The scaled benchmark includes two experiments:

- `biomedical_hidden_state_fidelity_qwen3_1_7b`
- `french_hidden_state_fidelity_qwen3_1_7b`

Both experiments use Qwen3-1.7B, a smaller member of the Qwen3 family used in the paper's French compression study. Held-out contexts live in `data/biomedical_contexts.json` and `data/french_contexts.json`.

The primary metric is mean squared error between hidden states from the original subtokenized sequence and hidden states from the new-token sequence at aligned post-token positions. Lower is better. The main benefit metric is hidden-state cosine similarity; higher is better. Constraint metrics are token-count reduction percentage and number of added tokens, which capture the paper's efficiency motivation and prevent improvements that simply fall back to the original tokenizer.

The paper's large-scale reference protocol used 5-shot `lm-evaluation-harness` evaluation on Open Medical-LLM tasks and FrenchBench. Those reported paper numbers are recorded in `scoring/reference.json`; this environment uses a smaller hidden-state-fidelity benchmark so the actual embedding-initialization objective can be evaluated within the available GPU budget.

The next submitted job adds a compact downstream check based on real MMLU medical multiple-choice questions containing the biomedical target terms. It scores answer-letter likelihood from prompts that include the target terms as inputs, preserving the paper's focus on input embedding quality without requiring newly added tokens to be generated as outputs.
