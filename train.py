"""
train.py — train the tiny GPT on Shakespeare.

The only task: given some characters, predict the NEXT character. Repeat millions of times.

Run:
    python train.py                 # default settings (~4.8M parameters, laptop-friendly)
    python train.py --max_iters 500 # quick test
"""

import argparse
import json
import math
import time

import torch

from model import GPT
from tokenizer import CharTokenizer

# ---------------------------------------------------------------------------
# Hyperparameters (settings chosen by us, not learned)
# ---------------------------------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument("--batch_size", type=int, default=32)      # sequences processed in parallel
p.add_argument("--block_size", type=int, default=128)     # context length: how far back it can look
p.add_argument("--n_embd", type=int, default=256)         # size of each token vector
p.add_argument("--n_head", type=int, default=8)           # attention heads per layer
p.add_argument("--n_layer", type=int, default=6)          # number of Transformer blocks
p.add_argument("--dropout", type=float, default=0.2)      # regularization against overfitting
p.add_argument("--max_iters", type=int, default=4000)     # training steps
p.add_argument("--lr", type=float, default=1e-3)          # peak learning rate
p.add_argument("--warmup_iters", type=int, default=100)
p.add_argument("--eval_interval", type=int, default=250)
p.add_argument("--eval_iters", type=int, default=50)     # batches averaged to estimate loss
p.add_argument("--seed", type=int, default=1337)
args = p.parse_args()

torch.manual_seed(args.seed)   # reproducibility: same seed -> same results

# Pick the fastest available hardware: NVIDIA GPU, Apple Silicon GPU (MPS), or CPU
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device: {device}")

# ---------------------------------------------------------------------------
# Data: text -> tokens -> train/val split
# ---------------------------------------------------------------------------
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

tok = CharTokenizer.from_text(text)
print(f"characters in dataset: {len(text):,}   vocab size: {tok.vocab_size}")

data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]   # 90% train, 10% validation (text the model never trains on)


def get_batch(split):
    """Pick `batch_size` random chunks. Target y is x shifted one character to the right.

    text  : "First Ci"
    x     : "First C"     -> the model reads this
    y     : "irst Ci"     -> and must predict this, one char at a time
    """
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - args.block_size, (args.batch_size,))
    x = torch.stack([d[i : i + args.block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + args.block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()   # no gradients needed when only measuring -> faster, less memory
def estimate_loss(model):
    """Average loss over many batches (a single batch is too noisy)."""
    out = {}
    model.eval()   # eval mode turns dropout OFF
    for split in ("train", "val"):
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            _, loss = model(*get_batch(split))
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()  # back to training mode (dropout ON)
    return out


def get_lr(it):
    """Learning-rate schedule: linear warmup, then cosine decay to 10% of the peak."""
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    progress = (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


# ---------------------------------------------------------------------------
# Model + optimizer
# ---------------------------------------------------------------------------
model = GPT(tok.vocab_size, args.block_size, args.n_embd, args.n_head, args.n_layer, args.dropout).to(device)
print(f"parameters: {model.num_params() / 1e6:.2f} M")
# AdamW = Adam with proper weight decay; the standard optimizer for Transformers
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

PROMPT = "ROMEO:"
SAMPLE_STEPS = {0, 1000, args.max_iters}


def sample_text(n_chars=200):
    """Generate text from the prompt so we can SEE the model improve."""
    model.eval()
    ctx = torch.tensor([tok.encode(PROMPT)], dtype=torch.long, device=device)
    out = tok.decode(model.generate(ctx, n_chars, temperature=0.8)[0].tolist())
    model.train()
    return out


history = {"step": [], "train_loss": [], "val_loss": [], "batch_step": [], "batch_loss": []}
samples = {}

# ---------------------------------------------------------------------------
# Training loop: forward -> loss -> backward -> update
# ---------------------------------------------------------------------------
t0 = time.time()
for it in range(args.max_iters + 1):
    for group in optimizer.param_groups:
        group["lr"] = get_lr(it)

    if it % args.eval_interval == 0 or it == args.max_iters:
        losses = estimate_loss(model)
        history["step"].append(it)
        history["train_loss"].append(losses["train"])
        history["val_loss"].append(losses["val"])
        print(
            f"step {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
            f"| val perplexity {math.exp(losses['val']):6.2f} | {time.time() - t0:6.1f}s"
        )

    if it in SAMPLE_STEPS:
        samples[it] = sample_text()
        print(f"--- sample @ step {it} ---\n{samples[it]}\n---------------------------")

    if it == args.max_iters:
        break

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)                 # 1. forward pass: predictions + loss
    optimizer.zero_grad(set_to_none=True)   # 2. clear old gradients
    loss.backward()                         # 3. backpropagation: compute gradients
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # avoid exploding gradients
    optimizer.step()                        # 4. gradient descent: nudge the weights

    if it % 10 == 0:
        history["batch_step"].append(it)
        history["batch_loss"].append(loss.item())

# ---------------------------------------------------------------------------
# Save everything
# ---------------------------------------------------------------------------
torch.save(
    {"model": model.state_dict(), "config": vars(args), "chars": tok.chars},
    "ckpt.pt",
)
with open("results.json", "w") as f:
    json.dump({"history": history, "samples": {str(k): v for k, v in samples.items()},
               "prompt": PROMPT, "params": model.num_params(), "device": device,
               "train_seconds": time.time() - t0, "config": vars(args)}, f, indent=2)
print(f"done in {time.time() - t0:.0f}s — saved ckpt.pt and results.json")
