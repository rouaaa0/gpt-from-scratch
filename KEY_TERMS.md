# Key terms to memorize

## Data
- **Token**: one unit of text turned into a number. It can be a character, a word piece or a word.
- **Tokenizer**: converts text ↔ numbers (`encode` / `decode`). Real GPTs, including Qwen, use **BPE** (sub-word pieces).
- **Vocabulary (vocab_size)**: the set of all possible tokens (Qwen2.5: about 150,000).
- **Train / validation split**: 90% to learn from, 10% never seen, used to measure honestly.
- **Context length (block_size)**: how many past tokens the model can see at once (Qwen2.5-3B: 32,768).
- **Batch**: several sequences processed in parallel.

## Model
- **Embedding**: a learned vector for each token (size `n_embd`).
- **Positional encoding**: adds word-order information. `PE(pos,2i) = sin(pos/10000^(2i/d))`.
- **Self-attention**: each token looks at the others and decides which matter.
  - **Query (Q)**: what am I looking for? **Key (K)**: what do I contain? **Value (V)**: what I share.
  - `Attention(Q,K,V) = softmax(QKᵀ / √d_k) · V`
  - **√d_k scaling**: keeps scores small so softmax doesn't saturate.
- **Causal mask**: a token can't see the future, which gives the attention triangle. This is what makes it a **decoder**.
- **Multi-head attention**: several attention "heads" in parallel, each learning different patterns.
- **Feed-forward / MLP**: after attention, each token is processed alone (Linear → GELU → Linear).
- **Transformer block**: attention + MLP. Stack N of them (`n_layer`).
- **Residual connection**: `x = x + f(x)`, so gradients flow easily through deep networks.
- **LayerNorm**: normalizes values to keep training stable.
- **Logits**: raw scores for each possible next token, before softmax.
- **Softmax**: turns scores into probabilities that sum to 1.
- **Parameters / weights**: the numbers the model learns (MiniGPT's Qwen2.5-3B: 3.1 B; GPT-3: 175 B).

## Training
- **Next-token prediction**: the core task. Guess the next token.
- **Cross-entropy loss**: `-log p(correct token)`. Lower is better. Random guessing = ln(vocab_size).
- **Perplexity**: `exp(loss)`, roughly "how many choices the model is torn between".
- **Forward pass → loss → backward pass (backpropagation) → optimizer step**: one training step.
- **Gradient**: the direction to change each weight to reduce the loss.
- **Gradient descent**: nudge weights against the gradient, repeatedly.
- **AdamW**: the standard optimizer for Transformers (Adam + weight decay).
- **Learning rate**: step size. **Warmup** (start small) + **cosine decay** (shrink at the end).
- **Gradient clipping**: caps huge gradients so training doesn't blow up.
- **Dropout**: randomly zeroes values while training to fight overfitting. Off at eval time.
- **Overfitting**: train loss ≪ val loss, meaning it memorized instead of learning.
- **Epoch vs step**: a step is one batch; an epoch is one pass over all the data.
- **MPS**: Apple Silicon GPU backend in PyTorch (CUDA is the NVIDIA one).

## Fine-tuning (what finetune.py does)
- **Fine-tuning**: keep training an already-trained model on new, smaller data to change its behavior.
- **LoRA (Low-Rank Adaptation)**: freeze the model and train small extra matrices (A×B) added to each
  layer. MiniGPT trained 8.8M of 503M parameters (1.75%), which is why it fits on a laptop.
- **Loss masking**: only learn from the answer. Question tokens get label `-100`, which cross-entropy ignores.
- **Validation / held-out set**: data never trained on, used to check the model learned, not memorized.
- **Catastrophic forgetting**: fine-tuning can erase old skills; a flat validation loss shows it didn't.
- **Gradient accumulation**: add gradients from several small batches before one optimizer step
  (1 conversation × 8 passes = a batch of 8 without needing the memory for 8 at once).
- **Gradient checkpointing**: recompute activations in the backward pass instead of storing them. Less memory, ~30% slower.
- **bfloat16**: 16-bit numbers with float32's range. Halves memory for the frozen weights.
- **Merging LoRA**: add the trained A×B into the original weights, giving one normal model file.
- **Attention sink**: the first token soaks up "spare" attention, so it looks bright in attention maps.

## Generation
- **Autoregressive**: generate one token, append it, feed it back in, repeat.
- **Sampling**: pick randomly according to probabilities (`torch.multinomial`), not always the top choice.
- **Temperature**: `softmax(z / T)`. T < 1 is safer and more repetitive; T > 1 is more creative or chaotic.
- **Top-k**: sample only from the k most likely tokens.

## Big picture
- **GPT** = Generative Pre-trained Transformer, a **decoder-only** Transformer.
- **Pre-training**: learning next-token prediction on huge amounts of text.
- **Instruction tuning**: fine-tuning a pre-trained model on question → answer conversations, so it answers instead of just continuing text. This is what makes Qwen2.5-3B-*Instruct* a chat model.
- **Chat template**: the special tokens that mark who is speaking (system / user / assistant) in the format the model was fine-tuned on.
- ChatGPT = the same idea × much bigger model + much more data + **fine-tuning / RLHF** to follow instructions.
