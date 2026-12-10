# MiniGPT

A ChatGPT-style chat app that runs entirely on your own device. No API key, no server
costs, and nothing you type leaves your computer.

**Try it online: https://rouaaa0.github.io/gpt-from-scratch/**

![MiniGPT answering with a Python code block](assets/chat.png)

<p align="center">
  <img src="assets/mobile.png" width="260" alt="MiniGPT on a phone, answering with a numbered list">
  &nbsp;&nbsp;
  <img src="assets/home.png" width="520" alt="MiniGPT start screen with suggested questions">
</p>

The online version runs a small model (Qwen2.5-0.5B) inside your browser with WebGPU, so there
is no server and no cost. The first reply takes about a minute while the model is fetched and
cached by the browser; after that it starts in seconds. Works best in a recent Chrome, Edge or
Safari on a laptop or desktop.

## Run it on your computer (bigger, smarter model)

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

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.png">
  <img src="assets/speed-light.png" alt="Bar chart of tokens per second: online with WebGPU 29.9, on the Mac with the 3B model 10.8, online without WebGPU 2.3">
</picture>

| How it runs | Model | Tokens per second |
|---|---|---|
| Online, browser with WebGPU | Qwen2.5-0.5B (WebLLM) | 29.9 |
| On your Mac, `python app.py` | Qwen2.5-3B (PyTorch, MPS) | 10.8 |
| Online, browser without WebGPU | Qwen2.5-0.5B (Transformers.js, CPU) | 2.3 |

The online version is faster because its model is 6 times smaller; the local 3B model gives
better, more accurate answers. Measured on a MacBook Air M3.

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
- **Online version:** GitHub Pages only serves static files, so there is no Python server. The
  page notices this and starts `web/worker.js` instead, which runs the model in the browser with
  [WebLLM](https://github.com/mlc-ai/web-llm) on the graphics card (WebGPU), in a background
  thread so the page stays smooth. A GitHub Actions workflow publishes `web/` on every push.

## Limits

The model's knowledge stops in 2024, and like any small language model it can state wrong
facts confidently. Check anything important.

## Files

| File | What it does |
|---|---|
| `app.py` | Flask server: serves the page and streams replies |
| `chat_model.py` | loads the model and generates answers |
| `web/index.html` | the chat interface |
| `web/worker.js` | runs the model in the browser (online version) |
| `assets/` | screenshots and the speed chart for this README |
| `.github/workflows/pages.yml` | publishes the online version to GitHub Pages |
| `KEY_TERMS.md` | the GPT / Transformer vocabulary behind the project |
