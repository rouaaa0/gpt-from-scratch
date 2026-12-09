"""
model.py — a tiny GPT (decoder-only Transformer), written from scratch in PyTorch.

Big picture
-----------
Input : a sequence of token ids, e.g. [46, 43, 50, 50, 53]  ("hello", one id per character)
Output: for EVERY position, a score (logit) for each of the 65 possible next characters.

Data flow through the model:

    token ids ─► token embedding ─┐
                                  + ─► [Block] x n_layer ─► LayerNorm ─► Linear ─► logits
    positions ─► positional enc. ─┘

    Block = x + Attention(LayerNorm(x))      # tokens talk to each other
            x + FeedForward(LayerNorm(x))    # each token "thinks" on its own
"""

import math

import torch
import torch.nn as nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# 1) Positional encoding
# ---------------------------------------------------------------------------
class SinusoidalPositionalEncoding(nn.Module):
    """
    Attention by itself has no idea about ORDER: "dog bites man" and
    "man bites dog" would look the same. So we add a unique "position signal"
    to every token embedding, using the formula from "Attention Is All You Need":

        PE(pos, 2i)   = sin(pos / 10000^(2i/d))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d))

    Each dimension pair is a sine/cosine wave with a different frequency,
    so each position gets a different fingerprint. It is fixed (not learned).
    """

    def __init__(self, block_size: int, n_embd: int):
        super().__init__()
        pe = torch.zeros(block_size, n_embd)
        pos = torch.arange(block_size).unsqueeze(1)                      # (T, 1)
        # 1 / 10000^(2i/d), computed in log-space for numerical stability
        div = torch.exp(torch.arange(0, n_embd, 2) * (-math.log(10000.0) / n_embd))
        pe[:, 0::2] = torch.sin(pos * div)   # even dimensions
        pe[:, 1::2] = torch.cos(pos * div)   # odd dimensions
        # register_buffer = saved with the model, moved to GPU with it, but NOT trained
        self.register_buffer("pe", pe)

    def forward(self, T: int) -> torch.Tensor:
        return self.pe[:T]                    # (T, n_embd)


# ---------------------------------------------------------------------------
# 2) Causal self-attention (multi-head)
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    """
    Every token produces three vectors:
        Query (Q): "what am I looking for?"
        Key   (K): "what do I contain?"
        Value (V): "what will I share if you pick me?"

        Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V

    - Q K^T        : similarity score between every pair of tokens
    - / sqrt(d_k)  : scaling, keeps scores small so softmax doesn't saturate
    - causal mask  : a token may only look at itself and the PAST (never the future),
                     which is why the attention picture is a triangle
    - softmax      : turn scores into weights that sum to 1
    - @ V          : weighted average of the values

    "Multi-head" = run several of these in parallel, each with its own smaller
    Q/K/V, so different heads can focus on different patterns.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = n_head
        self.head_size = n_embd // n_head
        # One big Linear computes Q, K and V for all heads at once (faster than 3*n_head small ones)
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)       # mixes the heads' outputs back together
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        # Lower-triangular matrix of ones: position t can see positions 0..t
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))
        self.last_att = None    # we keep the latest attention weights so we can plot them

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape                       # batch, time (sequence length), channels
        q, k, v = self.qkv(x).split(C, dim=2)   # each (B, T, C)
        # Split channels into heads: (B, T, C) -> (B, n_head, T, head_size)
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)

        # Scaled dot-product scores: (B, nh, T, hs) @ (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * k.size(-1) ** -0.5
        # Causal mask: future positions get -inf, so softmax gives them weight 0
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        self.last_att = att.detach()
        att = self.attn_dropout(att)

        y = att @ v                                         # (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)    # glue the heads back together
        return self.resid_dropout(self.proj(y))


# ---------------------------------------------------------------------------
# 3) Feed-forward network (MLP)
# ---------------------------------------------------------------------------
class FeedForward(nn.Module):
    """After tokens exchange information (attention), each one processes it alone.
    Expand to 4x width, apply a non-linearity (GELU), shrink back."""

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# 4) Transformer block
# ---------------------------------------------------------------------------
class Block(nn.Module):
    """One Transformer block: communication (attention) then computation (MLP).

    Two tricks that make deep networks trainable:
      - Residual connections  (x = x + f(x)): gradients flow straight through the "+"
      - Pre-LayerNorm         : normalize the input of each sub-layer to keep values stable
    """

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# 5) The full GPT
# ---------------------------------------------------------------------------
class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)   # id -> learned vector
        self.pos_enc = SinusoidalPositionalEncoding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)                    # final LayerNorm
        self.lm_head = nn.Linear(n_embd, vocab_size)        # vector -> score per character
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        # Small random weights (std 0.02, as in GPT-2) help training start smoothly
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        """
        idx     : (B, T) token ids
        targets : (B, T) the "correct next token" for each position (idx shifted by 1)
        returns : logits (B, T, vocab_size) and the loss (or None)
        """
        B, T = idx.shape
        assert T <= self.block_size, f"sequence length {T} > block_size {self.block_size}"
        x = self.token_emb(idx) + self.pos_enc(T)     # (B, T, C) — broadcasting adds PE to every batch row
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))           # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy = -log p(correct next char), averaged over every position.
            # cross_entropy wants (N, classes), so we flatten batch and time.
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Autoregressive generation: predict one char, append it, repeat.

            x_{t+1} ~ softmax(z_t / T)

        temperature T < 1 -> safer / more repetitive, T > 1 -> more random.
        top_k: only sample from the k most likely characters.
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]           # never feed more than block_size tokens
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature        # we only need the LAST position
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)   # sample (not argmax!)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
