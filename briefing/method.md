# Method

The paper (Dobler, Elliott & de Melo, "Token Distillation: Attention-Aware Input Embeddings
for New Tokens", arXiv 2505.20133) proposes **Token Distillation** for initialising input
embeddings of tokens added to a pretrained model.

For a new token t* whose original tokenization is [t1, ..., tn], the method:

1. Takes snippets that contain t*. The paper retrieves them from a corpus, at most 25 per
   token, truncated to 50 tokens.
2. Runs the frozen model on each snippet with the original tokenization (teacher) and with t*
   as one token (student).
3. Optimises only the new embedding e* so that the student's last-layer hidden states match
   the teacher's (MSE, Eq. 1). The positions compared are the aligned positions that attend
   to t*, i.e. those after it.

Settings:

- Initialisation from the subtoken mean.
- AdamW without weight decay, batch 16, 1 epoch.
- Linear warm-up over the first half of the steps, then a constant learning rate. The
  learning rate is swept per method.
- Joint optimisation of all new embeddings (App. C.9).

The paper also reports:

- **Token Distillation + αNTP:** a next-token-prediction loss scaled by
  α = sg(L_TD / L_NTP).
- **Further training helps:** 2 epochs (App. D, Table 14), earlier target layers (Fig. 2) and
  model-generated contexts (App. C.8, Table 7).

Baselines in the paper and here:

- **Random:** a per-channel normal fitted to the original embeddings.
- **Subtoken mean.**
- **NTP:** next-token prediction on the same snippets, training only the new embeddings.

## This reproduction

- `method/token_distill.py` implements Eq. 1 and all the baselines above:
  `--method token_distillation | token_distillation_alpha_ntp | token_distillation_ntp | ntp | mean | random`.
- Tokenization: a new token is a whole word with its leading space, i.e. exactly one
  pre-tokenizer chunk of the byte-level BPE tokenizer. Teacher and student positions
  therefore align one to one.
- Paper settings:
  - 25 snippets per token, windows of 50 original tokens;
  - batch 16, 1 epoch, warm-up over half the steps then constant;
  - last-layer hidden states;
  - subtoken-mean initialisation.
- The learning rate was swept on the visible slice for Token Distillation and NTP
  (1e-4 … 3e-3). The best value was 3e-4 in both settings, for both methods; α-NTP uses
  Token Distillation's rate. These are the defaults of `scripts/method.sh` and
  `scripts/baseline.sh`.
- `scripts/reproduce.sh` reruns the whole reference set (about 1 h on one H100/H200) and then
  both evaluations.

## Deviations (scale only)

- **Model:** Qwen3-1.7B instead of the paper's 3B–8B models (the paper's French experiments
  include Qwen3-8B).
- **Tokens:** 1,891 biomedical and 2,000 French new tokens. They were selected with the
  paper's App. C.1/C.2 recipe from the evaluated benchmarks, filtered against a PubMed /
  FineWeb-2 sample, and capped at the 2,000 most frequent. The paper uses about 2,600 and
  11,600.
- **Evaluation:** zero-shot letter scoring on benchmark questions that contain a new token,
  not 5-shot `lm-evaluation-harness` on the full benchmarks.
- **Not reproduced:** the LLM-as-a-judge definition evaluation. Answer-level and
  distribution-level behaviour matching are measured instead.
