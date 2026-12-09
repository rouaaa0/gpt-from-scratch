# Key terms to memorize

## Data
- **Token**: one unit of text turned into a number. Here, 1 character = 1 token (65 total).
- **Tokenizer**: converts text ↔ numbers (`encode` / `decode`). Real GPTs use **BPE** (sub-word pieces).
- **Vocabulary (vocab_size)**: the set of all possible tokens (65).
- **Train / validation split**: 90% to learn from, 10% never seen, used to measure honestly.
- **Context length (block_size)**: how many past tokens the model can see (128).
- **Batch**: several sequences processed in parallel (32).

## Model
- **Embedding**: a learned vector for each token (size `n_embd` = 256).
- **Positional encoding**: adds word-order information. `PE(pos,2i) = sin(pos/10000^(2i/d))`.
- **Self-attention**: each token looks at the others and decides which matter.
  - **Query (Q)**: what am I looking for? **Key (K)**: what do I contain? **Value (V)**: what I share.
  - `Attention(Q,K,V) = softmax(QKᵀ / √d_k) · V`
  - **√d_k scaling**: keeps scores small so softmax doesn't saturate.
- **Causal mask**: a token can't see the future, which gives the attention triangle. This is what makes it a **decoder**.
- **Multi-head attention**: several attention "heads" in parallel, each learning different patterns (8).
- **Feed-forward / MLP**: after attention, each token is processed alone (Linear → GELU → Linear).
- **Transformer block**: attention + MLP. Stack N of them (`n_layer` = 6).
- **Residual connection**: `x = x + f(x)`, so gradients flow easily through deep networks.
- **LayerNorm**: normalizes values to keep training stable.
- **Logits**: raw scores for each possible next token, before softmax.
- **Softmax**: turns scores into probabilities that sum to 1.
- **Parameters / weights**: the numbers the model learns (4.8 M here; GPT-3 has 175 B).

## Training
- **Next-token prediction**: the only task. Guess the next character.
- **Cross-entropy loss**: `-log p(correct token)`. Lower is better. Random guessing = ln(65) ≈ 4.17.
- **Perplexity**: `exp(loss)`, roughly "how many choices the model is torn between". Ours: 70 → 4.7.
- **Forward pass → loss → backward pass (backpropagation) → optimizer step**: one training step.
- **Gradient**: the direction to change each weight to reduce the loss.
- **Gradient descent**: nudge weights against the gradient, repeatedly.
- **AdamW**: the standard optimizer for Transformers (Adam + weight decay).
- **Learning rate**: step size. **Warmup** (start small) + **cosine decay** (shrink at the end).
- **Gradient clipping**: caps huge gradients so training doesn't blow up.
- **Dropout**: randomly zeroes values while training to fight overfitting. Off at eval time.
- **Overfitting**: train loss ≪ val loss, meaning it memorized instead of learning (ours: 1.31 vs 1.55, a mild gap).
- **Epoch vs step**: a step is one batch; an epoch is one pass over all the data.
- **MPS**: Apple Silicon GPU backend in PyTorch (CUDA is the NVIDIA one).

## Generation
- **Autoregressive**: generate one token, append it, feed it back in, repeat.
- **Sampling**: pick randomly according to probabilities (`torch.multinomial`), not always the top choice.
- **Temperature**: `softmax(z / T)`. T < 1 is safer and more repetitive; T > 1 is more creative or chaotic.
- **Top-k**: sample only from the k most likely tokens.

## Big picture
- **GPT** = Generative Pre-trained Transformer, a **decoder-only** Transformer.
- **Pre-training**: learning next-token prediction on lots of text (what we did).
- ChatGPT = the same idea × much bigger model + much more data + **fine-tuning / RLHF** to follow instructions.
