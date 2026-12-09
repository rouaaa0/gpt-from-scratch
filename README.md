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

## MiniGPT: a ChatGPT-style app that runs on your laptop

```bash
python app.py            # then open http://127.0.0.1:7860
```

A chat interface with saved chats, search, streaming replies, stop, copy, regenerate,
formatted answers (lists, code blocks) and response settings.

The tiny Shakespeare model above can imitate a style but can't answer questions, so the app
uses **Qwen2.5-0.5B-Instruct** (open-source, Apache 2.0, ~1 GB, downloaded automatically the
first time). It's the same decoder-only Transformer architecture, about 100x bigger, and
pre-trained on trillions of tokens, then **instruction-tuned** to follow questions. That last
step is the difference between "continue this text" and "answer the user".

**Limits:** it's still a small model. Its knowledge stops in 2024, and it can state wrong facts
confidently.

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
| `app.py` | Flask server for MiniGPT: streams the model's reply to the browser |
| `chat_model.py` | loads Qwen2.5-0.5B-Instruct and streams its answers |
| `web/index.html` | MiniGPT chat page (plain HTML/CSS/JS, chats saved in the browser) |

## Model config

`n_layer=6, n_head=8, n_embd=256, block_size=128, dropout=0.2`,
AdamW (lr 1e-3, weight decay 0.1), warmup + cosine LR decay, gradient clipping 1.0.

## Credits

Inspired by Andrej Karpathy's *"Let's build GPT: from scratch, in code, spelled out"* and
the paper *Attention Is All You Need* (Vaswani et al., 2017). Dataset: Tiny Shakespeare.
