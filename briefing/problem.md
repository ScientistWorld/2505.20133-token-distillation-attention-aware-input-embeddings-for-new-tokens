# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
# Problem Definition

Pretrained language models use a fixed tokenizer. Domain words that are not single tokens are split into multiple subtokens, which increases sequence length and can degrade behavior when a vocabulary is adapted after pretraining.

The task in this environment is to add biomedical whole-word tokens to a frozen causal language model and initialize their input embeddings. A method receives:

- a pretrained tokenizer and causal language model,
- a list of new biomedical token strings that are absent from the original vocabulary,
- short contexts containing those strings.

It must produce embedding vectors for the new tokens so that model behavior with the new single-token representation remains close to the original model behavior with the old multi-subtoken representation, while reducing token counts on contexts where the new terms occur.

The problem definition is method-agnostic: any approach may write compatible embedding artifacts under `checkpoints/<method>/new_embeddings.pt`, but evaluation must use the same held-out contexts and the same frozen base model.
