# Problem Definition

Pretrained language models use fixed tokenizers. Domain-specific or language-specific words that are missing from the original vocabulary are split into multiple subtokens, which increases sequence length and can degrade model behavior after vocabulary adaptation.

The task in this environment is to add new whole-word tokens to a frozen causal language model and initialize their input embeddings. A valid submission receives a pretrained tokenizer and model, a fixed list of new token strings, and short contexts containing those strings. It must produce embedding vectors for the new tokens so that model behavior with the new single-token representation remains close to the original model behavior with the old multi-subtoken representation, while reducing token counts on contexts where the new terms occur.

The problem definition is method-agnostic: any approach may write compatible embedding artifacts under `checkpoints/<method>/new_embeddings.pt`, but evaluation must use the same held-out contexts and frozen base model.
