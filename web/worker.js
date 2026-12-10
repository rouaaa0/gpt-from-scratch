// worker.js — runs MiniGPT's model inside the visitor's browser (used on GitHub Pages).
//
// It runs in a Web Worker (a background thread) so the page stays responsive.
// Two engines, picked automatically:
//   1. WebLLM (fast, ~30 words/s): Qwen2.5-0.5B-Instruct compiled for the graphics card via WebGPU.
//      Needs a recent Chrome, Edge or Safari. Download ~300 MB once, then cached by the browser.
//   2. Transformers.js on the CPU (WebAssembly): the backup when WebGPU is missing. Slower (~2 words/s).

const SYSTEM_PROMPT =
  "You are MiniGPT, a small assistant running in the user's web browser. " +
  "Answer clearly and concisely. Use Markdown lists or code blocks when they help. " +
  "If you are not sure about a fact, say so instead of guessing.";

let backend = null;      // { generate(messages, opts, onText), interrupt() }
let loading = null;
const cancelled = new Set();   // ids of requests the user stopped

const send = (m) => self.postMessage(m);

// ---------- engine 1: WebLLM on the GPU ----------
async function loadWebLLM(adapter) {
  const webllm = await import("https://esm.run/@mlc-ai/web-llm@0.2.89");
  // "f16" models need half-precision support on the GPU; otherwise use the f32 build
  const model = adapter.features.has("shader-f16")
    ? "Qwen2.5-0.5B-Instruct-q4f16_1-MLC"
    : "Qwen2.5-0.5B-Instruct-q4f32_1-MLC";
  const engine = await webllm.CreateMLCEngine(model, {
    initProgressCallback: (p) => send({ type: "progress", fraction: p.progress }),
  });
  return {
    async generate(messages, { temperature, max_new_tokens }, onText) {
      const stream = await engine.chat.completions.create({
        messages, stream: true, temperature, top_p: 0.9, max_tokens: max_new_tokens,
      });
      for await (const chunk of stream) {
        const t = chunk.choices[0]?.delta?.content;
        if (t) onText(t);
      }
    },
    interrupt: () => engine.interruptGenerate(),
  };
}

// ---------- engine 2: Transformers.js on the CPU ----------
async function loadTransformers() {
  const T = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1");
  const id = "onnx-community/Qwen2.5-0.5B-Instruct";
  const files = new Map();
  const progress_callback = (p) => {
    if (p.status === "progress" && p.total) {
      files.set(p.file, { loaded: p.loaded, total: p.total });
      let loaded = 0, total = 0;
      for (const f of files.values()) { loaded += f.loaded; total += f.total; }
      send({ type: "progress", fraction: loaded / total });
    }
  };
  const tokenizer = await T.AutoTokenizer.from_pretrained(id, { progress_callback });
  const model = await T.AutoModelForCausalLM.from_pretrained(id, { dtype: "q4", device: "wasm", progress_callback });
  const stopping = new T.InterruptableStoppingCriteria();
  return {
    async generate(messages, { temperature, max_new_tokens }, onText) {
      const inputs = tokenizer.apply_chat_template(messages, { add_generation_prompt: true, return_dict: true });
      const streamer = new T.TextStreamer(tokenizer, { skip_prompt: true, skip_special_tokens: true, callback_function: onText });
      stopping.reset();
      await model.generate({
        ...inputs, do_sample: true, temperature, top_p: 0.9, repetition_penalty: 1.1,
        max_new_tokens, streamer, stopping_criteria: stopping,
      });
    },
    interrupt: () => stopping.interrupt(),
  };
}

function load() {
  if (!loading) {
    loading = (async () => {
      let adapter = null;
      try { adapter = navigator.gpu && (await navigator.gpu.requestAdapter()); } catch {}
      backend = adapter ? await loadWebLLM(adapter) : await loadTransformers();
      send({ type: "ready", device: adapter ? "webgpu" : "wasm" });
    })().catch((e) => { loading = null; throw e; });   // allow another try
  }
  return loading;
}

// Requests run one after another (a queue), so a new message never overlaps a stopped one
let queue = Promise.resolve();
let runningId = null;

self.addEventListener("message", (e) => {
  const msg = e.data;
  if (msg.type === "generate") {
    queue = queue.then(async () => {
      try {
        await load();
        if (cancelled.has(msg.id)) return;    // stopped while the model was downloading
        runningId = msg.id;
        const chat = [{ role: "system", content: SYSTEM_PROMPT }, ...msg.messages.slice(-20)];
        await backend.generate(chat, msg, (text) => send({ type: "token", id: msg.id, text }));
        send({ type: "done", id: msg.id });
      } catch (err) {
        send({ type: "error", id: msg.id, message: String(err?.message || err) });
      } finally {
        runningId = null;
      }
    });
  } else if (msg.type === "interrupt") {
    cancelled.add(msg.id);
    if (runningId === msg.id && backend) backend.interrupt();
  }
});
