"""
finetune.py — train MiniGPT: fine-tune Qwen2.5-0.5B-Instruct with LoRA on a laptop.

What this does, step by step:
  1. Load a pre-trained chat model (Qwen2.5-0.5B-Instruct, ~494M parameters).
  2. Add LoRA adapters: small extra matrices inside every linear layer. Only these are trained
     (~1% of the parameters), so training fits in a laptop's memory and takes minutes, not days.
  3. Train on two kinds of conversations:
       - No Robots (HuggingFaceH4/no_robots): questions and answers written by people,
         to keep answers helpful and well written.
       - data/identity.json: questions like "Who are you?", so the model learns it is MiniGPT
         (before training it says it is Qwen, made by Alibaba Cloud).
  4. Loss masking: the model only learns from the ASSISTANT's words. The question tokens are
     given labels of -100, which PyTorch's cross-entropy ignores.
  5. Every few steps, measure loss on data the model never trains on (validation), save a log,
     and finally merge the LoRA weights into the model and save it to checkpoints/minigpt-0.5b.

Run:  python finetune.py          (about 30 minutes on a MacBook Air M3, plugged in)
Then: python make_graphs.py       (draws the training graphs into assets/)
"""

import json
import math
import os
import random
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OUT_DIR = "checkpoints/minigpt-0.5b"
LOG_FILE = "results/finetune_log.json"

# A neutral system prompt, used in training AND in testing, so the model's identity has to
# come from what it learned, not from being told "you are MiniGPT" in the prompt.
SYSTEM = "You are a helpful assistant."

# ---- hyperparameters (the knobs of training) ----
SEED = 42
N_TRAIN = 2000          # No Robots conversations used for training
N_VAL = 150             # held-out No Robots conversations, never trained on
IDENTITY_REPEATS = 3    # each identity question appears 3 times (with different answers)
MAX_LEN = 384           # longest conversation, in tokens
MICRO_BATCH = 1         # conversations per forward pass (1, to fit in laptop memory)
GRAD_ACCUM = 8          # passes per optimizer step -> effective batch of 8
LR = 2e-4               # learning rate (LoRA tolerates a higher one than full fine-tuning)
WARMUP = 15             # steps of slowly rising learning rate at the start
EVAL_EVERY = 20         # measure validation loss every N steps
LORA_RANK = 16          # size of the LoRA matrices

SAMPLE_PROMPTS = [
    "Who are you?",                        # in the identity training set
    "Do you have a name?",                 # held out: never seen in training
    "Explain overfitting in one sentence.",
    "Write a haiku about debugging code.",
]

random.seed(SEED)
torch.manual_seed(SEED)
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- data ----------------
def with_system(messages):
    return [{"role": "system", "content": SYSTEM}] + [m for m in messages if m["role"] != "system"]


def encode(tok, messages):
    """Token ids + labels for one conversation. Only the LAST assistant reply is learned from."""
    messages = with_system(messages)
    while messages and messages[-1]["role"] != "assistant":   # must end with an answer
        messages = messages[:-1]
    if len(messages) < 3:
        return None
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > MAX_LEN or f_ids[: len(p_ids)] != p_ids:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]          # -100 = "don't learn this token"
    return {"input_ids": f_ids, "labels": labels}


def build_data(tok):
    ds = load_dataset("HuggingFaceH4/no_robots")
    train_pool = ds["train"].shuffle(seed=SEED)
    train = []
    for ex in train_pool:
        e = encode(tok, ex["messages"])
        if e:
            train.append(e)
        if len(train) == N_TRAIN:
            break
    val = [e for e in (encode(tok, ex["messages"]) for ex in ds["test"].shuffle(seed=SEED)) if e][:N_VAL]

    ident = json.load(open("data/identity.json"))
    id_train = [encode(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": a}])
                for q in ident["train"] for a in random.sample(ident["answers"], IDENTITY_REPEATS)]
    id_val = [encode(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": ident["answers"][i % 3]}])
              for i, q in enumerate(ident["heldout"])]
    train += id_train
    random.shuffle(train)
    return train, val, id_val


def batches(examples, size, pad_id):
    """Group examples into padded tensors. Padding is masked out of the attention and the loss."""
    for i in range(0, len(examples), size):
        chunk = examples[i : i + size]
        n = max(len(e["input_ids"]) for e in chunk)
        ids = torch.full((len(chunk), n), pad_id)
        labels = torch.full((len(chunk), n), -100)
        mask = torch.zeros((len(chunk), n), dtype=torch.long)
        for j, e in enumerate(chunk):
            L = len(e["input_ids"])
            ids[j, :L] = torch.tensor(e["input_ids"])
            labels[j, :L] = torch.tensor(e["labels"])
            mask[j, :L] = 1
        yield ids.to(device), labels.to(device), mask.to(device)


# ---------------- helpers ----------------
def lm_loss(model, ids, mask, labels):
    """Cross-entropy on the answer tokens of ONE conversation (batch size 1).

    The model's last layer scores all ~152,000 words of its vocabulary at every position, which
    is the biggest memory cost in training. We only learn from the answer, so we ask the model
    for scores at the answer positions only (logits_to_keep) and compute the loss ourselves.
    Position i predicts token i+1, so we keep positions whose NEXT token has a label.
    """
    keep = (labels[0, 1:] != -100).nonzero().squeeze(1)
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep).logits[0].float()
    return torch.nn.functional.cross_entropy(logits, labels[0, keep + 1]), len(keep)


@torch.no_grad()
def eval_loss(model, examples, pad_id):
    """Average cross-entropy per learned token, on data the model does not train on."""
    model.eval()
    total, count = 0.0, 0
    for ids, labels, mask in batches(examples, 1, pad_id):
        loss, n = lm_loss(model, ids, mask, labels)
        total += loss.item() * n
        count += n
    model.train()
    if device == "mps":
        torch.mps.empty_cache()
    return total / count


@torch.no_grad()
def answers(model, tok):
    model.eval()
    out = {}
    for q in SAMPLE_PROMPTS:
        msgs = with_system([{"role": "user", "content": q}])
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
        gen = model.generate(**enc, max_new_tokens=90, do_sample=False, pad_token_id=tok.eos_token_id)
        out[q] = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    model.train()
    return out


def lr_at(step, total):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, total - WARMUP)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))   # cosine down to 10%


# ---------------- main ----------------
def main():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    train, val, id_val = build_data(tok)
    print(f"train {len(train)} conversations, val {len(val)}, identity held-out {len(id_val)}, device {device}")

    # bfloat16 halves memory for the frozen base weights; PEFT keeps the small LoRA weights in float32
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to(device)
    model.config.use_cache = False
    # Gradient checkpointing: don't store every layer's activations for the backward pass;
    # recompute them instead. Slower (~30%), but uses far less memory on a 16 GB laptop.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=LORA_RANK, lora_alpha=2 * LORA_RANK, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {trainable:,} of {total_params:,} ({100 * trainable / total_params:.2f}%)")

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    steps = math.ceil(len(train) / (MICRO_BATCH * GRAD_ACCUM))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)

    log = {"base_model": BASE_MODEL, "steps": steps, "trainable_params": trainable, "total_params": total_params,
           "n_train": len(train), "n_val": len(val), "train": [], "eval": []}
    print("measuring the model before training...")
    log["before"] = answers(model, tok)
    log["eval"].append({"step": 0, "val": eval_loss(model, val, pad_id), "identity": eval_loss(model, id_val, pad_id)})
    print(f"step 0  val {log['eval'][-1]['val']:.3f}  identity {log['eval'][-1]['identity']:.3f}")

    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    micro = list(batches(train, MICRO_BATCH, pad_id))
    model.train()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps)
        step_loss = 0.0
        for ids, labels, mask in micro[step * GRAD_ACCUM : (step + 1) * GRAD_ACCUM]:
            loss = lm_loss(model, ids, mask, labels)[0] / GRAD_ACCUM
            loss.backward()                                   # gradients add up across micro-batches
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if device == "mps":
            torch.mps.empty_cache()                           # give freed memory back to macOS
        log["train"].append({"step": step + 1, "loss": step_loss, "lr": lr_at(step, steps)})

        if (step + 1) % EVAL_EVERY == 0 or step + 1 == steps:
            e = {"step": step + 1, "val": eval_loss(model, val, pad_id), "identity": eval_loss(model, id_val, pad_id)}
            log["eval"].append(e)
            mins = (time.time() - t0) / 60
            print(f"step {step + 1}/{steps}  train {step_loss:.3f}  val {e['val']:.3f}  identity {e['identity']:.3f}  "
                  f"{mins:.1f} min", flush=True)
            json.dump(log, open(LOG_FILE, "w"), indent=1)

    log["minutes"] = (time.time() - t0) / 60
    log["after"] = answers(model, tok)
    json.dump(log, open(LOG_FILE, "w"), indent=1)

    # Merge LoRA into the normal weights, so the result loads like any Hugging Face model
    merged = model.merge_and_unload().to(torch.float16)
    merged.config.use_cache = True
    merged.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    print(f"done in {log['minutes']:.1f} min, saved to {OUT_DIR}")
    for q in SAMPLE_PROMPTS:
        print(f"\nQ: {q}\nBEFORE: {log['before'][q][:200]}\nAFTER:  {log['after'][q][:200]}")


if __name__ == "__main__":
    main()
