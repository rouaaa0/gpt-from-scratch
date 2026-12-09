"""
app.py — a chat web interface (MiniGPT) for the trained GPT.

Run:
    python app.py
then open http://127.0.0.1:7860 in your browser.

How the chat works under the hood
---------------------------------
The model was trained only on Shakespeare play scripts, which look like:

    ROMEO:
    But soft, what light through yonder window breaks?

    JULIET:
    It is my lady, O, it is my love!

It has never seen a "user / assistant" conversation. So we disguise the chat as a
play script: the user's messages are spoken by ROMEO, the model's replies by JULIET.
We end the script with "JULIET:\\n", so the model's only possible move is to write
Juliet's next speech, i.e. our reply. We stop at the first blank line (end of the
speech). The character names stay hidden; the page just shows a normal chat.
"""

import threading

import torch
from flask import Flask, Response, jsonify, request, send_from_directory

from model import GPT
from tokenizer import CharTokenizer

USER_NAME = "ROMEO"     # who speaks the user's messages in the hidden script
BOT_NAME = "JULIET"     # who speaks the model's replies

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
    """Keep only characters the model knows; it would crash on anything else.
    Blank lines inside a message are removed, because a blank line means 'end of speech'."""
    for bad, good in REPLACEMENTS.items():
        text = text.replace(bad, good)
    text = "".join(c for c in text if c in tok.stoi)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def build_script(messages) -> str:
    """[{'role': 'user'|'assistant', 'content': '...'}] -> hidden play script ending in 'JULIET:\\n'."""
    parts = []
    for m in messages[-12:]:    # recent turns only; the model sees just the last 128 characters anyway
        text = clean(str(m.get("content", "")))
        if text:
            name = USER_NAME if m.get("role") == "user" else BOT_NAME
            parts.append(f"{name}:\n{text}\n\n")
    if not parts:
        return ""
    return "".join(parts) + f"{BOT_NAME}:\n"


@torch.no_grad()
def stream_reply(script: str, max_new_tokens: int, temperature: float, top_k: int):
    """Generate one character at a time and yield it immediately (live typing effect).

    Same loop as GPT.generate() in model.py, but we yield every new character
    and stop as soon as the speech ends (a blank line).
    """
    idx = torch.tensor([tok.encode(script)], dtype=torch.long, device=device)
    out = ""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]          # the model's memory: last 128 characters
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature        # temperature: softmax(z / T)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
        ch = tok.itos[idx_next.item()]
        if not out and ch.isspace():                   # ignore leading whitespace
            continue
        out += ch
        if out.endswith("\n\n"):                       # blank line = the speech is over
            break
        yield ch


@app.get("/")
def index():
    return send_from_directory("web", "index.html")


@app.get("/api/info")
def info():
    return jsonify(params=model.num_params(), block_size=model.block_size,
                   vocab_size=tok.vocab_size, device=device)


@app.post("/api/chat")
def chat():
    data = request.get_json(force=True, silent=True) or {}
    messages = data.get("messages", [])
    if not isinstance(messages, list) or not messages:
        return jsonify(error="send at least one message"), 400
    try:
        temperature = min(max(float(data.get("temperature", 0.8)), 0.1), 2.0)
        max_new = min(max(int(data.get("max_tokens", 300)), 20), 800)
        top_k = min(max(int(data.get("top_k", 0)), 0), tok.vocab_size)
    except (TypeError, ValueError):
        return jsonify(error="bad settings"), 400

    script = build_script(messages)
    if not script:
        return jsonify(error="MiniGPT only knows English letters and basic punctuation. Try another message."), 400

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
