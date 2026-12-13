# Problem Definition

Pretrained language models use a tokenizer that is fixed at pretraining time. Domain terms
and words of under-represented languages are split into several subtokens. This lengthens
sequences (more compute) and can hurt the model. Adding these words to the vocabulary as
single tokens shortens the sequences. However, each new token then needs an input embedding,
and a poor embedding changes how the model behaves.

**Task.** Add a fixed list of new whole-word tokens to a frozen causal language model
(Qwen/Qwen3-1.7B) and produce an input embedding for every new token. The adapted model reads
text with each listed word collapsed into its single new token. It should behave as the
original model does when it reads the same text with its original subtokens. The transformer
weights, the original embeddings and the output layer stay frozen. Only the new input
embedding rows are produced. New tokens are input-only: they are never predicted.

Two settings:

- **Biomedical domain adaptation.** 1,891 English biomedical words, e.g. `" mmHg"`,
  `" tenderness"`, `" gestation"`.
- **French language adaptation.** 2,000 French words, e.g. `" cheveux"`, `" peau"`,
  `" enfant"`.

Each token string includes its leading space, which is the form the word takes after a space.
A new token replaces exactly the original subtokens that spell `" word"` when the word stands
alone, i.e. preceded by a space and not part of a longer letter run.

**Inputs a method receives:**

- the frozen base model;
- the token lists (`data/<domain>_tokens.json`);
- 25 short corpus snippets per token (`data/<domain>_token_contexts.json`), drawn from PubMed
  abstracts for biomedical and from FineWeb-2 French for French;
- a visible development slice of benchmark questions (`eval/train/data/`).

A method may also use the frozen model itself, e.g. to run it or generate text with it.

**Output.** One artifact per domain at `checkpoints/<method>/<domain>/new_embeddings.pt`. It is
a torch file loadable with `torch.load(..., weights_only=True)`:
`{"tokens": [... exactly the listed token strings ...], "embeddings": FloatTensor[N, 2048]}`.

**What is measured.** Behaviour on held-out multiple-choice benchmark questions that contain
the new words, under the compressed tokenization. Compression is fixed by the token list
(about 5.7% fewer prompt tokens on biomedical questions and 11.8% on French questions), so
every valid submission gets the same speed-up. The question is how much of the original
model's behaviour and task accuracy it keeps.
