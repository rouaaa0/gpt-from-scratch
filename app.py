"""
app.py — a small web interface to talk with the trained GPT.

Run:
    python app.py
then open http://127.0.0.1:7860 in your browser.

How the "chat" works
--------------------
The model is NOT a question-answering assistant. It only knows how to continue a
Shakespeare play script, which looks like:

    ROMEO:
    But soft, what light through yonder window breaks?

    JULIET:
    ...

So we turn the conversation into a script: every message becomes "NAME:\\ntext\\n\\n".
The model then writes the next speech: it picks a character name itself and
says something. We stop at the first blank line (the end of that speech).
"""

import threading

import torch
from flask import Flask, Response, jsonify, request, send_from_directory

from model import GPT
from tokenizer import CharTokenizer

# ---------------------------------------------------------------------------
# Load the trained model once, when the server starts
# ---------------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
ckpt = torch.load("ckpt.pt", map_location=device, weights_only=True)
cfg = ckpt["config"]
tok = CharTokenizer(ckpt["chars"])
model = GPT(tok.vocab_size, cfg["block_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], dropout=0.0)
model.load_state_dict(ckpt["model"])
model.to(device).eval()
lock = threading.Lock()   # one generation at a time (the model is shared)

# Characters people often type that are not in the 65-character vocabulary
REPLACEMENTS = {"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-", "…": "...", "\t": " "}

app = Flask(__name__, static_folder="web")


def clean(text: str) -> str:
    """Keep only characters the model knows; it would crash on anything else."""
    for bad, good in REPLACEMENTS.items():
        text = text.replace(bad, good)
    return "".join(c for c in text if c in tok.stoi)


def clean_name(name: str) -> str:
    """Speaker names are written in capitals in the play scripts, e.g. 'ROMEO'."""
    name = "".join(c for c in name.upper() if c.isalpha() or c == " ").strip()
    return name or "ROMEO"


def build_script(history) -> str:
    """Turn [{'speaker': 'ROMEO', 'text': 'Hello'}, ...] into a play script."""
    parts = []
    for msg in history[-12:]:   # recent turns only; the model sees just the last 128 chars anyway
        text = clean(str(msg.get("text", ""))).strip()
        if text:
            parts.append(f"{clean_name(str(msg.get('speaker', '')))}:\n{text}\n\n")
    return "".join(parts)


@torch.no_grad()
def stream_reply(script: str, max_new_tokens: int, temperature: float, top_k: int):
    """Generate one character at a time and yield it immediately (live typing effect).

    Same loop as GPT.generate() in model.py, but we yield every new character
    and stop as soon as the speech ends (a blank line).
    """
    idx = torch.tensor([tok.encode(script)], dtype=torch.long, device=device)
    out = ""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]               # the model's memory: last 128 chars
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
        ch = tok.itos[idx_next.item()]
        out += ch
        # Skip blank lines at the very start, stop at the first blank line after the speech
        if out.strip() == "":
            out = ""
            continue
        if out.endswith("\n\n"):
            break
        yield ch


@app.get("/")
def index():
    return send_from_directory("web", "index.html")


@app.get("/api/info")
def info():
    return jsonify(params=model.num_params(), block_size=model.block_size,
                   vocab_size=tok.vocab_size, device=device)


@app.post("/api/reply")
def reply():
    data = request.get_json(force=True, silent=True) or {}
    history = data.get("history", [])
    if not isinstance(history, list) or not history:
        return jsonify(error="send at least one message"), 400
    try:
        temperature = min(max(float(data.get("temperature", 0.8)), 0.1), 2.0)
        max_new = min(max(int(data.get("max_tokens", 300)), 20), 800)
        top_k = min(max(int(data.get("top_k", 0)), 0), tok.vocab_size)
    except (TypeError, ValueError):
        return jsonify(error="bad settings"), 400

    script = build_script(history)
    if not script:
        return jsonify(error="message is empty after removing unsupported characters"), 400

    def generate():
        with lock:
            yield from stream_reply(script, max_new, temperature, top_k)

    # Streaming response: the browser receives characters as they are generated
    return Response(generate(), mimetype="text/plain; charset=utf-8",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    print(f"model loaded on {device}: {model.num_params() / 1e6:.1f}M parameters")
    print("open http://127.0.0.1:7860")
    # 127.0.0.1 = only reachable from this computer
    app.run(host="127.0.0.1", port=7860, threaded=True)
