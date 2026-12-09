"""
chat_model.py — a real, pretrained chat model (Qwen2.5-0.5B-Instruct) for MiniGPT.

How it differs from a model trained on a laptop
-----------------------------------------------
Qwen2.5-0.5B-Instruct is a decoder-only Transformer (the GPT architecture) that was:
  1. pre-trained on trillions of tokens of web text, books and code, then
  2. instruction-tuned (fine-tuned on question -> answer conversations).
Step 2 is what turns "continue this text" into "answer the user".

It is free and open-source (Apache 2.0), about 1 GB, and runs locally on the Mac.
Its knowledge stops in 2024 and, being small, it can state wrong facts confidently.
"""

import os
import threading

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria,
                          StoppingCriteriaList, TextIteratorStreamer)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_PROMPT = (
    "You are MiniGPT, a small assistant running locally on the user's laptop. "
    "Answer clearly and concisely. Use Markdown lists or code blocks when they help. "
    "If you are not sure about a fact, say so instead of guessing."
)


class _StopFlag(StoppingCriteria):
    """Lets us stop generation early, e.g. when the user presses Stop in the browser."""

    def __init__(self):
        self.stop = False

    def __call__(self, input_ids, scores, **kwargs):
        return self.stop


class PretrainedChat:
    def __init__(self, device: str):
        self.device = device
        self.tok = None
        self.model = None
        self._load_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self):
        """Load once (about 5 seconds). Uses the local copy if it was already downloaded."""
        with self._load_lock:
            if self.loaded:
                return
            dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
            try:
                tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
                model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, local_files_only=True)
            except OSError:   # not downloaded yet -> fetch it from Hugging Face (~1 GB)
                tok = AutoTokenizer.from_pretrained(MODEL_ID)
                model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
            self.tok = tok
            self.model = model.to(self.device).eval()

    def num_params(self) -> int:
        return 494_032_768   # Qwen2.5-0.5B, so /api/info can answer before the model is loaded

    def stream(self, messages, max_new_tokens: int, temperature: float, top_k: int):
        """Yield the reply piece by piece while the model writes it."""
        self.load()
        chat = [{"role": "system", "content": SYSTEM_PROMPT}]
        for m in messages[-20:]:
            role = "user" if m.get("role") == "user" else "assistant"
            content = str(m.get("content", ""))[:4000].strip()
            if content:
                chat.append({"role": role, "content": content})

        # The chat template wraps every message in the special tokens Qwen was fine-tuned with
        enc = self.tok.apply_chat_template(chat, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}

        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        stop = _StopFlag()
        kwargs = dict(**enc, streamer=streamer, max_new_tokens=max_new_tokens,
                      do_sample=True, temperature=temperature, top_p=0.9,
                      top_k=top_k or 0,    # 0 = top-k off
                      stopping_criteria=StoppingCriteriaList([stop]),
                      pad_token_id=self.tok.eos_token_id)
        # generate() runs in a background thread and pushes text into the streamer
        thread = threading.Thread(target=self.model.generate, kwargs=kwargs, daemon=True)
        thread.start()
        try:
            for piece in streamer:
                if piece:
                    yield piece
        finally:
            stop.stop = True    # browser disconnected or reply finished: stop generating
            thread.join()
