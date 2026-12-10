"""
make_graphs.py — draws the training graphs for the README from results/finetune_log.json
and the trained model in checkpoints/minigpt-0.5b. Run after finetune.py.

Makes a light and a dark version of each graph (GitHub shows the one matching the reader's theme):
  assets/loss-*.png          loss curves: training, validation, and identity questions never trained on
  assets/before-after-*.png  the same questions answered before and after training
  assets/attention-*.png     what the trained model "looks at" when reading a sentence
"""

import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from transformers import AutoModelForCausalLM, AutoTokenizer

LOG = json.load(open("results/finetune_log.json"))
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", base="#c2c2c2",
                  card="#f9f9f9", blue="#257de0", orange="#f47230", aqua="#00b894",
                  ramp=["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", base="#474747",
                 card="#222222", blue="#338ced", orange="#e76624", aqua="#00a888",
                 ramp=["#191919", "#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"]),
}


def style(ax, c):
    ax.set_facecolor(c["bg"])
    ax.grid(color=c["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(c["base"])
    ax.tick_params(colors=c["ink2"], labelsize=9, length=0)


def header(fig, c, title, sub):
    fig.text(0.03, 0.955, title, color=c["ink"], fontsize=15, fontweight="bold", va="top")
    fig.text(0.03, 0.895, sub, color=c["ink2"], fontsize=10, va="top")


# ---------------- 1. loss curves ----------------
def loss_chart(mode, c):
    # The last step is a leftover partial batch (2090 is not a multiple of 8), so its loss
    # is not comparable with full steps; leave it out of the training line.
    tr = LOG["train"][: LOG["n_train"] // 8]
    steps = np.array([t["step"] for t in tr]); loss = np.array([t["loss"] for t in tr])
    k = 15                                                        # moving average window
    smooth = np.convolve(loss, np.ones(k) / k, mode="valid"); s_steps = steps[k - 1:]
    ev = LOG["eval"]
    e_steps = [e["step"] for e in ev]; val = [e["val"] for e in ev]; ident = [e["identity"] for e in ev]

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
    fig.patch.set_facecolor(c["bg"]); style(ax, c)
    ax.plot(steps, loss, color=c["blue"], alpha=0.25, linewidth=1)
    ax.plot(s_steps, smooth, color=c["blue"], linewidth=2, label="training loss (smoothed)")
    ax.plot(e_steps, val, color=c["orange"], linewidth=2, marker="o", markersize=4.5,
            markeredgecolor=c["bg"], markeredgewidth=1.5, label="validation loss (No Robots answers never trained on)")
    ax.plot(e_steps, ident, color=c["aqua"], linewidth=2, marker="o", markersize=4.5,
            markeredgecolor=c["bg"], markeredgewidth=1.5, label="identity questions never trained on")
    # direct labels at the ends of the lines
    for y, col, name in ((val[-1], c["orange"], f"{val[-1]:.2f}"), (ident[-1], c["aqua"], f"{ident[-1]:.2f}")):
        ax.annotate(name, (e_steps[-1], y), xytext=(8, 0), textcoords="offset points", va="center",
                    color=c["ink"], fontsize=10, fontweight="bold")
    ax.annotate(f"{ident[0]:.2f}", (0, ident[0]), xytext=(8, 4), textcoords="offset points",
                color=c["ink"], fontsize=10, fontweight="bold")
    ax.set_xlim(-3, LOG["steps"] * 1.06); ax.set_ylim(0, None)
    ax.set_xlabel("training step (8 conversations each)", color=c["ink2"], fontsize=10)
    ax.set_ylabel("cross-entropy loss (lower is better)", color=c["ink2"], fontsize=10)
    leg = ax.legend(loc="upper right", frameon=False, fontsize=9.5)
    for t in leg.get_texts():
        t.set_color(c["ink"])
    header(fig, c, "Training MiniGPT: the loss goes down",
           f"LoRA fine-tuning of Qwen2.5-0.5B-Instruct on a MacBook Air M3 · {LOG['steps']} steps · "
           f"{LOG['minutes']:.0f} minutes · {LOG['trainable_params'] / 1e6:.1f}M of "
           f"{LOG['total_params'] / 1e6:.0f}M parameters trained")
    fig.subplots_adjust(left=0.08, right=0.95, top=0.82, bottom=0.11)
    fig.savefig(f"assets/loss-{mode}.png", facecolor=c["bg"]); plt.close(fig)


# ---------------- 2. before / after answers ----------------
def clip(text, width, lines):
    out = [w for line in text.splitlines() for w in (textwrap.wrap(line, width) or [""])]   # keeps line breaks
    return "\n".join(out[:lines]) + (" …" if len(out) > lines else "")


def before_after(mode, c):
    qs = list(LOG["before"].keys())
    fig = plt.figure(figsize=(12, 2.0 + 1.85 * len(qs)), dpi=200)
    fig.patch.set_facecolor(c["bg"])
    header(fig, c, "Same questions, before and after training",
           "Greedy decoding, same prompt. “Do you have a name?” was never in the training data.")
    top, row_h = 0.80, 0.78 / len(qs)
    for col, (title, key, x0) in enumerate((("Before (Qwen2.5-0.5B-Instruct)", "before", 0.215),
                                             ("After training (MiniGPT)", "after", 0.605))):
        fig.text(x0, top + 0.02, title, color=c["ink"] if col else c["ink2"], fontsize=11, fontweight="bold")
    for i, q in enumerate(qs):
        y = top - (i + 1) * row_h
        fig.text(0.03, y + row_h * 0.55, clip(q, 22, 3), color=c["ink"], fontsize=10.5, fontweight="bold", va="center")
        for key, x0, border in (("before", 0.205, c["grid"]), ("after", 0.595, c["blue"])):
            ax = fig.add_axes([x0, y + row_h * 0.06, 0.375, row_h * 0.88]); ax.axis("off")
            ax.add_patch(FancyBboxPatch((0.005, 0.02), 0.99, 0.96, boxstyle="round,pad=0,rounding_size=0.03",
                                        fc=c["card"], ec=border, lw=1.6 if key == "after" else 1,
                                        transform=ax.transAxes, mutation_aspect=0.3))
            ax.text(0.04, 0.86, clip(LOG[key][q], 50, 6), color=c["ink"], fontsize=9.2, va="top",
                    family="monospace", transform=ax.transAxes, linespacing=1.45)
    fig.savefig(f"assets/before-after-{mode}.png", facecolor=c["bg"]); plt.close(fig)


# ---------------- 3. attention heatmap ----------------
def attention_data():
    tok = AutoTokenizer.from_pretrained("checkpoints/minigpt-0.5b")
    model = AutoModelForCausalLM.from_pretrained("checkpoints/minigpt-0.5b", torch_dtype=torch.float32,
                                                 attn_implementation="eager")   # eager = returns attention maps
    text = "The cat sat on the mat because it was warm and soft."
    enc = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    layer = len(out.attentions) // 2                     # a middle layer: 12 of 24
    att = out.attentions[layer][0].mean(0).numpy()       # average of the 14 heads
    words = [tok.decode([i]).strip() or "·" for i in enc["input_ids"][0]]
    return att, words, layer, len(out.attentions)


def attention_chart(mode, c, data):
    att, words, layer, n_layers = data
    n = len(words)
    shown = np.where(np.tril(np.ones((n, n))) > 0, att, np.nan)
    # The first word soaks up "spare" attention (an attention sink), which would wash out
    # everything else, so the color scale tops out at the strongest NON-first-word value.
    vmax = np.nanmax(shown[1:, 1:])
    cmap = LinearSegmentedColormap.from_list("ramp", c["ramp"]); cmap.set_bad(c["bg"]); cmap.set_over(c["ramp"][-1])

    fig, ax = plt.subplots(figsize=(9.5, 8.6), dpi=200)
    fig.patch.set_facecolor(c["bg"]); ax.set_facecolor(c["bg"])
    im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=vmax)
    ax.set_xticks(range(n)); ax.set_xticklabels(words, rotation=60, ha="right", color=c["ink"], fontsize=10)
    ax.set_yticks(range(n)); ax.set_yticklabels(words, color=c["ink"], fontsize=10)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("…looks back at this word", color=c["ink2"], fontsize=10)
    ax.set_ylabel("this word…", color=c["ink2"], fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, extend="max")
    cb.outline.set_visible(False); cb.ax.tick_params(colors=c["ink2"], labelsize=8.5, length=0)
    cb.set_label("attention weight (stronger color = looks there more)", color=c["ink2"], fontsize=9)
    header(fig, c, "What MiniGPT looks at while reading",
           f"Attention in layer {layer} of {n_layers}, averaged over 14 heads. Each row only sees words to its left,\n"
           "so the map is a triangle. The first word's column is capped: it takes “spare” attention (an attention sink).")
    fig.subplots_adjust(left=0.12, right=0.9, top=0.84, bottom=0.12)
    fig.savefig(f"assets/attention-{mode}.png", facecolor=c["bg"]); plt.close(fig)


if __name__ == "__main__":
    data = attention_data()
    for mode, c in THEMES.items():
        loss_chart(mode, c)
        before_after(mode, c)
        attention_chart(mode, c, data)
        print("saved", mode)
