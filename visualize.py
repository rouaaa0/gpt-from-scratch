"""
visualize.py — make the two portfolio charts from a finished training run.

    images/loss_curve.png : loss going down + generated text at step 0 / 1,000 / final
    images/attention.png  : last-layer attention weights on "The king is dead, long liv"

Run after train.py:   python visualize.py
"""

import json
import math
import os
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from model import GPT
from tokenizer import CharTokenizer

os.makedirs("images", exist_ok=True)

# Shared dark style
BG, PANEL, FG, MUTED, TEAL = "#0d1117", "#161b22", "#e6edf3", "#8b949e", "#2dd4bf"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#30363d", "font.size": 11,
})
TEAL_CMAP = LinearSegmentedColormap.from_list("teal", ["#0f1b24", "#115e59", TEAL, "#ccfbf1"])

with open("results.json") as f:
    res = json.load(f)
hist = res["history"]

# ---------------------------------------------------------------------------
# Chart 1: loss curve + samples
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(12, 8.5))
ax = fig.add_axes([0.08, 0.42, 0.88, 0.48])

# Per-batch loss is noisy -> show it faint, plus a moving average
bs, bl = np.array(hist["batch_step"]), np.array(hist["batch_loss"])
win = 10
smooth = np.convolve(bl, np.ones(win) / win, mode="valid")
ax.plot(bs, bl, color=TEAL, alpha=0.15, lw=1, label="train loss (per batch)")
ax.plot(bs[win - 1:], smooth, color=TEAL, lw=2, label="train loss (smoothed)")
ax.plot(hist["step"], hist["val_loss"], "o--", color="#f0abfc", ms=4, lw=1.2,
        label="validation loss (unseen text)")

sample_steps = sorted(int(s) for s in res["samples"])
for s in sample_steps:
    i = hist["step"].index(s)
    ax.scatter([s], [hist["val_loss"][i]], s=60, color="white", zorder=5)

final_val = hist["val_loss"][-1]
ax.set_title("loss goes down, the text gets real", loc="left", fontsize=16, color=FG, pad=22)
ax.text(0, 1.02, f'samples from my tiny GPT ({res["params"]/1e6:.1f}M params), prompt "{res["prompt"]}"'
        f"   ·   final val loss {final_val:.3f}  =  perplexity {math.exp(final_val):.2f}",
        transform=ax.transAxes, color=MUTED, fontsize=10)
ax.set_xlabel("training step")
ax.set_ylabel("cross-entropy loss")
ax.set_ylim(0.8, max(hist["val_loss"]) + 0.3)
ax.grid(color="#30363d", lw=0.5)
ax.legend(facecolor=PANEL, edgecolor="#30363d", labelcolor=FG, loc="upper right")

# Three text boxes underneath
for j, s in enumerate(sample_steps):
    text = res["samples"][str(s)][len(res["prompt"]):].strip()
    lines = []
    for raw in text.splitlines():
        lines += textwrap.wrap(raw, 34) or [""]
    body = "\n".join(lines[:11])
    x0 = 0.08 + j * 0.30
    box = fig.add_axes([x0, 0.04, 0.28, 0.28])
    box.set_xticks([]); box.set_yticks([])
    final = s == sample_steps[-1]
    for sp in box.spines.values():
        sp.set_color(TEAL if final else "#30363d"); sp.set_linewidth(2 if final else 1)
    box.text(0.05, 0.92, f"step {s:,}", color=TEAL if final else FG, fontsize=11,
             weight="bold", va="top", transform=box.transAxes)
    box.text(0.05, 0.78, body, family="monospace", fontsize=9, color=FG if final else MUTED,
             va="top", transform=box.transAxes)

fig.savefig("images/loss_curve.png", dpi=150)
plt.close(fig)
print("saved images/loss_curve.png")

# ---------------------------------------------------------------------------
# Chart 2: attention heatmap of the last layer
# ---------------------------------------------------------------------------
ckpt = torch.load("ckpt.pt", map_location="cpu", weights_only=True)
cfg = ckpt["config"]
tok = CharTokenizer(ckpt["chars"])
model = GPT(tok.vocab_size, cfg["block_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], 0.0)
model.load_state_dict(ckpt["model"])
model.eval()

phrase = "The king is dead, long liv"
with torch.no_grad():
    model(torch.tensor([tok.encode(phrase)]))
att = model.blocks[-1].attn.last_att[0]          # (n_head, T, T) for the last layer
att_mean = att.mean(0).numpy()                   # average over heads
att_mean = np.ma.masked_where(np.triu(np.ones_like(att_mean), k=1) == 1, att_mean)  # hide the future

labels = [c if c != " " else "·" for c in phrase]
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(att_mean, cmap=TEAL_CMAP, vmin=0, vmax=np.percentile(att_mean.compressed(), 98))
ax.set_facecolor(BG)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, family="monospace")
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, family="monospace")
ax.set_xlabel("...looks back at this character (key)")
ax.set_ylabel("this character (query)...")
ax.set_title("attention weights, last layer (mean of heads)", loc="left", fontsize=15, pad=14)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.text(0.60, 0.95,
        "how to read it\n\n"
        "each row is one character\n"
        "brighter = it looks there more\n"
        "it can only look back,\n"
        "so you get a triangle",
        transform=ax.transAxes, va="top", fontsize=10, color=MUTED, linespacing=1.5)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("ignores  →  focuses")
fig.tight_layout()
fig.savefig("images/attention.png", dpi=150)
plt.close(fig)
print("saved images/attention.png")
