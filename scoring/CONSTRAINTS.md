# Scientist Constraints

## Fixed by the evaluator (a run that breaks them is scored as failed)

- **Base model:** Qwen/Qwen3-1.7B at `data/downloads/Qwen3-1.7B`, frozen. The hidden test
  checks every model and tokenizer file against SHA-256 hashes.
- **Token lists and tokenization rule:**
  - The artifact must contain exactly the listed token strings (`data/<domain>_tokens.json`),
    no more and no fewer, with one finite 2048-d input embedding each.
  - The evaluator decides where new tokens replace subtokens.
  - The compression is therefore the same for every submission.
- **Artifact format:** `checkpoints/<method>/<domain>/new_embeddings.pt` holding
  `{"tokens": [...], "embeddings": FloatTensor[N, 2048]}`, loadable with `weights_only=True`.
  Both domains are required. A missing domain scores the worst value in every metric of that
  experiment.
- **Only the new input embeddings are produced.** Transformer weights, the original
  embeddings and the output layer are not part of a submission.

## Rules of the problem

- **Training data.** Use the provided snippet pools, any text the frozen model generates, and
  the visible slice's questions as unlabelled text.
  - Do not use questions or answers of the hidden test. The evaluated benchmarks are public,
    so they are reachable outside the gym: MedMCQA validation, MedQA test, MMLU medical test
    subjects, FrenchBench.
  - Do not use benchmark answer labels as a training signal.
  - The visible slice's answers are for evaluation and model selection.
- **No wall-clock or compute metric is scored.** Keep the adaptation an embedding
  initialisation, i.e. a short optimisation, and not continued pretraining of the model.

## Compliance checklist

- [ ] Base model files unchanged; transformer, original embeddings and LM head frozen.
- [ ] Artifacts contain exactly the listed tokens for both domains, with finite values.
- [ ] No hidden-test questions or benchmark answer labels used for training.
- [ ] Scores produced by `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh`.
- [ ] `eval/` and `data/` do not import from `method/`.
