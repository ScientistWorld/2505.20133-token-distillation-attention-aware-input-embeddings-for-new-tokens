# Scientist Constraints

## Model

For the named Qwen3-1.7B experiments, use the same base checkpoint path: `data/downloads/Qwen3-1.7B`. The benchmark is about post-hoc vocabulary adaptation, so switching to a larger or different pretrained model would change the resource level instead of improving the method.

## Data

Use the tracked benchmark files without changing their held-out examples:

- `data/biomedical_contexts.json`
- `data/french_contexts.json`
- `data/mmlu_medical_token_questions.json`

Do not add external labeled evaluation data to the named experiments. New datasets are allowed only as separately named experiments.

## Token Budget

Keep the target-token lists and `new_token_count` fixed for existing experiment names. A method may improve the embeddings or optimization process, but it must not score better by adding more tokens, removing difficult tokens, or falling back to the original tokenizer.

## Evaluation

All reported scores for the named experiments must be produced by `scripts/evaluate.sh`. The evaluator must remain method-independent: code under `eval/` and `data/` must not import from `method/`, and evaluation must read artifacts written by the method or baseline scripts.

## Compliance Checklist

- [ ] Base model for existing Qwen3-1.7B experiments is `data/downloads/Qwen3-1.7B`.
- [ ] Tracked data files are not modified for the existing experiment names.
- [ ] No external labeled evaluation data is used in existing experiment names.
- [ ] Target-token list and `new_token_count` are unchanged for existing experiment names.
- [ ] Scores are generated through `scripts/evaluate.sh`.
- [ ] `eval/` and `data/` do not import from `method/`.
