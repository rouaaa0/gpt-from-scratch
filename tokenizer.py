"""
tokenizer.py — character-level tokenizer.

A neural network only understands numbers, so we map each character to an integer.
Vocabulary = every distinct character in the training text (65 for Shakespeare).

    encode("hi")   -> [46, 47]
    decode([46, 47]) -> "hi"

Real GPTs use sub-word tokenizers (BPE, ~50k-200k tokens) so one token is often
a whole word piece. Character-level is simpler and perfect for learning.
"""


class CharTokenizer:
    def __init__(self, chars):
        self.chars = sorted(set(chars))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}   # string -> int
        self.itos = {i: ch for i, ch in enumerate(self.chars)}   # int -> string

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(text)

    def encode(self, s: str) -> list:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)
