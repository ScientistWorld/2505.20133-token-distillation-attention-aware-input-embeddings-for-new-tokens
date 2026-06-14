# Method

The paper proposes Token Distillation for initializing embeddings of newly added tokens.

For each new token string, the original tokenizer represents the string as multiple subtokens. Token Distillation keeps the pretrained transformer frozen and learns only the new input embedding rows. For a context containing a target token:

1. Run the original model on the original subtokenized sequence and save teacher hidden states.
2. Tokenize the same text with a tokenizer that includes the new token as a single token.
3. Inject the trainable new embedding at the new-token position while all original token embeddings and transformer weights remain frozen.
4. Optimize the new embedding to minimize mean squared error between teacher and student hidden states at aligned positions after the target token.

The paper initializes Token Distillation from the mean of the original subtoken embeddings, uses AdamW without weight decay, and optimizes on retrieved contexts containing each target token. This reproduction implements that computation directly in `method/token_distill.py`. It also includes the paper's subtoken-mean, random, and next-token-prediction embedding baselines.

## Deviations

The paper's main biomedical experiments used 3B-8B models, about 2,600 new tokens, PubMed retrieval, and downstream medical QA accuracy. This reproduction uses Qwen3-1.7B, 12 biomedical tokens, 12 French tokens, and small tracked context sets to fit the available budget. The algorithm is unchanged; only scale and data source are reduced.
