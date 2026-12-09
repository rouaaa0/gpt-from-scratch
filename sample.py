"""
sample.py — generate new "Shakespeare" with the trained model.

    python sample.py
    python sample.py --prompt "JULIET:" --tokens 500 --temperature 0.7
"""

import argparse

import torch

from model import GPT
from tokenizer import CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--prompt", default="ROMEO:")
p.add_argument("--tokens", type=int, default=500)
p.add_argument("--temperature", type=float, default=0.8)  # lower = safer, higher = wilder
p.add_argument("--top_k", type=int, default=None)
p.add_argument("--seed", type=int, default=None)
args = p.parse_args()

if args.seed is not None:
    torch.manual_seed(args.seed)

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# Rebuild the exact same model and tokenizer that were used for training
ckpt = torch.load("ckpt.pt", map_location=device, weights_only=True)  # weights_only: safe loading, no arbitrary code
cfg = ckpt["config"]
tok = CharTokenizer(ckpt["chars"])
model = GPT(tok.vocab_size, cfg["block_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], dropout=0.0)
model.load_state_dict(ckpt["model"])
model.to(device).eval()

# Characters not seen in training can't be encoded; tell the user clearly
unknown = set(args.prompt) - set(tok.chars)
if unknown:
    raise SystemExit(f"prompt contains characters not in the vocabulary: {unknown}")

ctx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
out = model.generate(ctx, args.tokens, temperature=args.temperature, top_k=args.top_k)
print(tok.decode(out[0].tolist()))
