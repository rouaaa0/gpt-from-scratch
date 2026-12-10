"""
app.py — MiniGPT, a ChatGPT-style chat that runs entirely on this computer.

The model is Qwen2.5-3B-Instruct (see chat_model.py): a free, open-source
GPT-style (decoder-only Transformer) chat model, pre-trained on trillions of
tokens and fine-tuned to answer questions.

Run:
    python app.py
then open http://127.0.0.1:7860 in your browser.
"""

import os
import threading

import torch
from flask import Flask, Response, jsonify, request, send_from_directory

from chat_model import MODEL_ID, PretrainedChat

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
lock = threading.Lock()   # one reply at a time (the model shares the GPU)
# Hugging Face sets SPACE_ID when the app runs on Spaces; used for the "running on ..." label
WHERE = "on Hugging Face" if os.environ.get("SPACE_ID") else "on this computer"

# Load the model in the background so the page opens right away
pretrained = PretrainedChat(device)
threading.Thread(target=pretrained.load, daemon=True).start()

app = Flask(__name__, static_folder="web")


@app.get("/")
def index():
    return send_from_directory("web", "index.html")


@app.get("/api/info")
def info():
    return jsonify(name="MiniGPT", model=MODEL_ID, params=pretrained.num_params(), device=device,
                   loaded=pretrained.loaded, where=WHERE)


@app.post("/api/chat")
def chat():
    data = request.get_json(force=True, silent=True) or {}
    messages = data.get("messages", [])
    if not isinstance(messages, list) or not messages:
        return jsonify(error="Send at least one message."), 400
    try:
        temperature = min(max(float(data.get("temperature", 0.7)), 0.1), 2.0)
        max_new = min(max(int(data.get("max_tokens", 400)), 20), 1000)
    except (TypeError, ValueError):
        return jsonify(error="Invalid settings."), 400

    def generate():
        with lock:
            yield from pretrained.stream(messages, max_new, temperature, top_k=0)

    # Streaming response: the browser receives the reply as it is written
    return Response(generate(), mimetype="text/plain; charset=utf-8",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    print(f"MiniGPT ({MODEL_ID}) is loading on {device}...")
    print("open http://127.0.0.1:7860")
    # 127.0.0.1 = only reachable from this computer
    app.run(host="127.0.0.1", port=7860, threaded=True)
