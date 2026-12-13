# Research Direction

## Research problem

Post-hoc vocabulary adaptation of a frozen causal language model. Input embeddings are needed
for added whole-word tokens, so that the compressed tokenization keeps the original model's
behaviour and accuracy.

## In scope

Better ways to obtain the new input embeddings, for example:

- **Objectives:** what to match (hidden states at which layers, output distributions), and
  how to combine or weight objectives.
- **Contexts:** selection, generation, more or better-matched text.
- **Initialisation:** starting points for the optimisation.
- **Optimisation:** schedules, budgets, joint vs per-token updates, regularisation such as
  embedding norm.
- **Other initialisers:** predictive or analytic initialisers that use the frozen model.

## Out of bounds

- Changing the base model, its weights, its original embeddings or its output layer.
- Changing the token lists, the tokenization rule or the prompts. Omitting tokens, or falling
  back to the original subtokens.
- Training on hidden-test questions, or on benchmark answer labels.
- Methods aimed at the evaluator rather than at behaviour preservation, e.g. targeting the
  answer letters.
