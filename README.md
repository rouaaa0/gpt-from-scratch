# MiniGPT

A ChatGPT-style chat app that runs entirely on your own laptop. No API key, no internet
needed after the first download, and nothing leaves your computer.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py            # then open http://127.0.0.1:7860
```

The first start downloads the model (Qwen2.5-3B-Instruct, about 6 GB) from Hugging Face.
It needs about 8 GB of free RAM. On an Apple Silicon Mac it runs on the GPU (MPS).

Lower on memory? Use the small model instead (about 1 GB, faster, less accurate):

```bash
MINIGPT_MODEL=Qwen/Qwen2.5-0.5B-Instruct python app.py
```

## Features

- Streaming replies, written word by word
- Chats saved in the browser, with search and delete
- Formatted answers: lists, headings, code blocks with a copy button
- Stop, copy and regenerate
- Response settings: creativity (temperature) and max length
- Works on desktop and phone screens

## How it works

- `chat_model.py` loads **Qwen2.5-3B-Instruct**, an open-source GPT-style model (decoder-only
  Transformer). It was pre-trained on trillions of tokens, then **instruction-tuned** on
  question → answer conversations, which is what turns "continue this text" into "answer the user".
- The conversation is formatted with the model's **chat template** (system / user / assistant
  turns), and the reply is generated on a background thread and streamed to the browser.
- `app.py` is a small Flask server. `web/index.html` is the whole interface: plain HTML, CSS
  and JavaScript, no build step.

## Limits

The model's knowledge stops in 2024, and like any small language model it can state wrong
facts confidently. Check anything important.

## Files

| File | What it does |
|---|---|
| `app.py` | Flask server: serves the page and streams replies |
| `chat_model.py` | loads the model and generates answers |
| `web/index.html` | the chat interface |
| `KEY_TERMS.md` | the GPT / Transformer vocabulary behind the project |
