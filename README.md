# Build GPT from scratch 🎭

A tiny GPT (decoder-only Transformer) written from scratch in PyTorch and trained on
Shakespeare's plays. It runs on a laptop (Apple M3, ~19 minutes).
It works the same way as ChatGPT, just much smaller.

![loss curve](images/loss_curve.png)

## Results

| | |
|---|---|
| Parameters | **4.8 M** |
| Dataset | Tiny Shakespeare, 1.1 M characters, 65-character vocabulary |
| Training | 4,000 steps, batch 32 × 128 characters, Apple M3 GPU (MPS) |
| Final validation loss | **1.55** (perplexity **4.7**) |
| Starting loss | 4.26 (perplexity 70, i.e. random guessing) |

Sample from the final model (prompt `ROMEO:`):

```
ROMEO:
O, then, sir, and we may be suffer right.

DUKE OF AUMERLE:
O, my Lord of Gloucester!
```

## How it works

1. **Tokenize**: every character becomes a number (`a → 39`). 65 possible tokens.
2. **Embed**: each token id becomes a learned vector of 256 numbers, plus a
   **sinusoidal positional encoding** so the model knows word order:
   `PE(pos, 2i) = sin(pos / 10000^(2i/d))`
3. **Attention**: every character looks back at earlier characters and decides which matter:
   `Attention(Q, K, V) = softmax(QKᵀ / √d_k) V`, with a **causal mask** so it can't look at the future.
4. **6 Transformer blocks**: attention + feed-forward MLP, with residual connections and LayerNorm.
5. **Predict**: a score for each of the 65 possible next characters. The loss is cross-entropy.
6. **Generate**: sample a character, append it, repeat: `x_{t+1} ~ softmax(z_t / T)`.

![attention](images/attention.png)

*Last-layer attention on "The king is dead, long liv". It's a triangle because a character can only look back.*

## Chat with it: MiniGPT

```bash
python app.py            # needs ckpt.pt from train.py; then open http://127.0.0.1:7860
```

A chat interface for the model: a sidebar with saved chats, new chat, search, delete, live
streaming replies, stop, copy and regenerate, plus temperature, length and top-k settings.

**How a play-script model becomes a chat:** the model has only ever seen Shakespeare scripts
(`NAME:\nspeech\n\n`). So the conversation is disguised as a script: your messages are
spoken by ROMEO, and the prompt ends with `JULIET:\n`, which leaves the model only one move:
write Juliet's next speech, i.e. the reply. Generation stops at the first blank line. The names
stay hidden, so it looks like a normal chat.

**Honest limits:** the replies sound like Shakespeare but don't really answer, because a
4.8M-parameter model trained on 1 MB of plays learns style, not meaning. It also only remembers
the last 128 characters of the conversation.

## Run it yourself

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
curl -L -o data/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python train.py          # ~20 min on an M-series Mac, writes ckpt.pt + results.json
python visualize.py      # writes images/*.png
python sample.py --prompt "JULIET:" --temperature 0.8
```

## Files

| File | What it does |
|---|---|
| `tokenizer.py` | character ↔ number |
| `model.py` | positional encoding, attention, MLP, Transformer block, GPT, `generate()` |
| `train.py` | data batches, training loop, LR schedule, evaluation, saves checkpoint |
| `sample.py` | load the checkpoint and write new text |
| `visualize.py` | loss-curve and attention-heatmap charts |
| `app.py` | Flask server: turns the chat into a play script, streams the reply character by character |
| `web/index.html` | MiniGPT chat interface (plain HTML/CSS/JS, chats saved in the browser) |

## Model config

`n_layer=6, n_head=8, n_embd=256, block_size=128, dropout=0.2`,
AdamW (lr 1e-3, weight decay 0.1), warmup + cosine LR decay, gradient clipping 1.0.

## Credits

Inspired by Andrej Karpathy's *"Let's build GPT: from scratch, in code, spelled out"* and
the paper *Attention Is All You Need* (Vaswani et al., 2017). Dataset: Tiny Shakespeare.
