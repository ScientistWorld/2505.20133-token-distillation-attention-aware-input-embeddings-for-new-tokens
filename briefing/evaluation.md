# Evaluation

The reusable evaluator is `scripts/evaluate.sh`. It calls only code in `eval/` and reads submitted artifacts from `checkpoints/`; it does not import or rerun any solution code.

The scaled benchmark includes five reproduced experiments:

- `biomedical_hidden_state_fidelity_qwen3_1_7b`
- `french_hidden_state_fidelity_qwen3_1_7b`
- `biomedical_continuation_qwen3_1_7b`
- `french_continuation_qwen3_1_7b`
- `mmlu_medical_token_mc_qwen3_1_7b`

These experiments use Qwen3-1.7B as a fixed base model. Held-out contexts live in `data/biomedical_contexts.json`, `data/french_contexts.json`, and `data/mmlu_medical_token_questions.json`.

The model-state fidelity experiments score whether compact tokenized inputs keep the frozen model's internal activations close to the original tokenizer's activations on held-out contexts. The continuation experiments score held-out continuation likelihood after target terms appear in the prompt. The downstream multiple-choice experiment scores answer accuracy and answer likelihood on a compact medical question set.

Constraint metrics include token-count reduction percentage, the number of added tokens, and behavior gaps from original tokenization. These capture the efficiency motivation and prevent improvements that simply fall back to the original tokenizer or add more vocabulary entries.

The original large-scale reference protocol used 5-shot `lm-evaluation-harness` evaluation on Open Medical-LLM tasks and FrenchBench. Those published numbers are recorded in `scoring/reference.json`; this environment uses smaller tracked data slices so vocabulary-adaptation behavior can be evaluated within the available GPU budget.
