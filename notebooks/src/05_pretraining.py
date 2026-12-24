# %% [markdown]
# # 05 · Pretraining on unlabeled data (Chapter 5)
# *Study notebook for* Build a Large Language Model (From Scratch) *by Sebastian Raschka*
#
# ![roadmap](../figures/roadmap_ch05.png)
#
# | | |
# |---|---|
# | **Book** | Chapter 5, sections 5.1–5.5 |
# | **Summary** | [the chapter as one story](../docs/summaries/5-pretraining.md), also on [the illustrated scroll](https://rouaaguesmi1.github.io/undrestanding-llms/book.html#ch-5) |
# | **Video** | Raschka's free course, video 5 "Pretraining LLMs on unlabeled data" (2 h 36 min, [playlist](https://www.youtube.com/playlist?list=PLTKMiZHVd_2IIEsoJrWACkIxLRdfMlw11)) |
# | **Code** | `llm_from_scratch/train.py`, `generation.py`, `gpt2_weights.py` |
# | **Time** | ~90 min; training takes ~5–10 min on a laptop CPU (set `LLMFS_QUICK=1` for a 1-epoch run) |
#
# ## TL;DR
# 1. **Loss** = cross-entropy: the average of `−log p(correct next token)`. Random model: ≈ ln(50,257) ≈ 10.8.
#    **Perplexity** = `exp(loss)`.
# 2. The **training loop**: forward → loss → `zero_grad` → `backward` → `step`, over many batches and epochs;
#    watch training *and* validation loss.
# 3. A 124M model trained on one short story **memorizes** it (training loss → 0.4, validation loss stays high = overfitting).
# 4. **Decoding** controls randomness: **temperature** flattens/sharpens the distribution, **top-k** keeps only the k best tokens.
# 5. Real pretraining is expensive, so we **load OpenAI's GPT-2 weights** into our own `GPTModel`.
#
# ## The idea in plain words
# Training is a guessing game played millions of times: hide the next word, let the model guess, measure how
# surprised it was by the right answer (the loss), and nudge all 163 million knobs slightly so it would be a bit
# less surprised next time.

# %%
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llm_from_scratch").is_dir())
sys.path.insert(0, str(ROOT))

import os
import time
import tiktoken
import torch
from llm_from_scratch.data import create_dataloader_v1, load_the_verdict
from llm_from_scratch.generation import (TOY_LOGITS, TOY_VOCAB, generate, generate_text_simple,
                                         softmax_with_temperature, text_to_token_ids, token_ids_to_text)
from llm_from_scratch.model import GPT_CONFIG_124M, GPTModel
from llm_from_scratch.paths import CACHE_DIR, FIGURES_DIR, get_device
from llm_from_scratch.plots import plot_curves
from llm_from_scratch.train import calc_loss_loader, train_model_simple

QUICK = os.environ.get("LLMFS_QUICK") == "1"      # 1 epoch instead of 10 for a fast check
device = get_device(verbose=True)

GPT_CONFIG_TRAIN = {**GPT_CONFIG_124M, "context_length": 256}   # shorter context: cheaper to train
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_TRAIN)
model.eval()
tokenizer = tiktoken.get_encoding("gpt2")

# %% [markdown]
# ## 1 · How bad is an untrained model? (book §5.1.1)

# %%
token_ids = generate_text_simple(model, text_to_token_ids("Every effort moves you", tokenizer), max_new_tokens=10,
                                 context_size=GPT_CONFIG_TRAIN["context_length"])
print(token_ids_to_text(token_ids, tokenizer))

# %% [markdown]
# ## 2 · Measuring it: cross-entropy and perplexity (book §5.1.2)
# ![loss pipeline](../figures/ch5_loss_pipeline.png)

# %%
inputs = torch.tensor([[16833, 3626, 6100],    # "every effort moves"
                       [40, 1107, 588]])        # "I really like"
targets = torch.tensor([[3626, 6100, 345],      # " effort moves you"
                        [1107, 588, 11311]])    # " really like chocolate"
with torch.no_grad():
    logits = model(inputs)
probas = torch.softmax(logits, dim=-1)
print("probas shape:", probas.shape)
print("greedy guesses:", token_ids_to_text(torch.argmax(probas, dim=-1)[0], tokenizer), "| targets:",
      token_ids_to_text(targets[0], tokenizer))

target_probas = torch.cat([probas[b, [0, 1, 2], targets[b]] for b in range(2)])
print("p(target):", target_probas)
log_probas = torch.log(target_probas)
print("log p:", log_probas, "-> -mean:", -log_probas.mean())

loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
print("cross_entropy:", loss, "| perplexity:", torch.exp(loss))

# %% [markdown]
# `cross_entropy` takes `(N, classes)` logits and `(N,)` targets, hence `flatten(0, 1)`: batch and position are
# merged into one long list of 6 predictions. It applies log-softmax internally, so you pass **logits**, never
# probabilities.
#
# ## 3 · Training and validation data (book §5.1.3)

# %%
text_data = load_the_verdict()
print(f"characters: {len(text_data):,} | tokens: {len(tokenizer.encode(text_data)):,}")

split_idx = int(0.90 * len(text_data))
torch.manual_seed(123)
train_loader = create_dataloader_v1(text_data[:split_idx], batch_size=2, max_length=256, stride=256,
                                    drop_last=True, shuffle=True)
val_loader = create_dataloader_v1(text_data[split_idx:], batch_size=2, max_length=256, stride=256,
                                  drop_last=False, shuffle=False)
print("train batches:", len(train_loader), "| val batches:", len(val_loader))
print("train tokens:", sum(x.numel() for x, _ in train_loader), "| val tokens:", sum(x.numel() for x, _ in val_loader))

model.to(device)
with torch.no_grad():
    print("initial training loss:", calc_loss_loader(train_loader, model, device))
    print("initial validation loss:", calc_loss_loader(val_loader, model, device))

# %% [markdown]
# Both ≈ 10.98 ≈ ln(50,257): the model is guessing uniformly. 5,145 tokens is a *tiny* dataset (GPT-3 saw 300
# billion), chosen so training runs in minutes on a laptop.
#
# ## 4 · The training loop (book §5.2)
# Same five lines as Appendix A, plus periodic evaluation and a text sample after each epoch.
#
# ### 🔮 Predict
# After 10 epochs, will the **validation** loss keep falling like the training loss? Why or why not?

# %%
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_TRAIN).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
num_epochs = 1 if QUICK else 10

start = time.time()
train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device, num_epochs=num_epochs, eval_freq=5, eval_iter=5,
    start_context="Every effort moves you", tokenizer=tokenizer)
print(f"Training completed in {(time.time() - start) / 60:.2f} minutes.")

# %%
steps = [5 * i for i in range(len(train_losses))]
plot_curves(steps, {"training loss": train_losses, "validation loss": val_losses}, "training step", "cross-entropy loss",
            "Pretraining GPT-2 small (163M) on one short story",
            "training loss keeps falling; validation loss stalls after ~2 epochs: memorization",
            path=None if QUICK else FIGURES_DIR / "result_ch5_pretraining_loss.png");

# %% [markdown]
# The model went from noise to grammatical English, then started **reciting the story** (look at the last sample:
# it is a passage from the training text). The gap between training (~0.4) and validation (~6.4) loss is
# overfitting: far too many parameters for 5,000 tokens.
#
# ## 5 · Decoding strategies: controlling randomness (book §5.3)
# Greedy decoding (`argmax`) always picks the same token, so the same prompt always gives the same text.
# Sampling from the probabilities adds variety. Two knobs shape the distribution first.

# %%
inverse_vocab = {v: k for k, v in TOY_VOCAB.items()}

def print_sampled_tokens(probas, n=1_000):
    torch.manual_seed(123)
    sample = [torch.multinomial(probas, num_samples=1).item() for _ in range(n)]
    counts = torch.bincount(torch.tensor(sample), minlength=len(probas))
    return {inverse_vocab[i]: int(c) for i, c in enumerate(counts)}

for T in (1, 0.1, 5):
    print(f"T = {T:>3}:", print_sampled_tokens(softmax_with_temperature(TOY_LOGITS, T)))

# %% [markdown]
# ![temperature](../figures/ch5_temperature.png)
# ![top-k](../figures/ch5_topk.png)
#
# Now the trained model with both knobs (`top_k=25`, `temperature=1.4`):

# %%
model.eval()
torch.manual_seed(123)
token_ids = generate(model, text_to_token_ids("Every effort moves you", tokenizer).to(device), max_new_tokens=15,
                     context_size=GPT_CONFIG_TRAIN["context_length"], top_k=25, temperature=1.4)
print(token_ids_to_text(token_ids, tokenizer))

# %% [markdown]
# Different from the memorized passage, because sampling picks less likely tokens too.
#
# ## 6 · Saving and loading weights (book §5.4)
# Save the optimizer state too if you want to continue training later: AdamW keeps two running averages per
# parameter, so the checkpoint is ~3× the model size (~1.9 GB here). It goes to the cache folder, not the repo.

# %%
ckpt = CACHE_DIR / "ch5_model_and_optimizer.pth"
ckpt.parent.mkdir(parents=True, exist_ok=True)
torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()}, ckpt)
print(f"saved {ckpt.stat().st_size / 1e9:.2f} GB to {ckpt}")

checkpoint = torch.load(ckpt, map_location=device, weights_only=True)
model = GPTModel(GPT_CONFIG_TRAIN).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
model.eval();

# %% [markdown]
# ## 7 · Loading OpenAI's pretrained GPT-2 (book §5.5)
# OpenAI trained GPT-2 on ~40 GB of web text, which would cost far more than a laptop can do. Its weights are public.
# The book downloads the original TensorFlow checkpoint; this repo reads the same weights from Hugging Face's
# `safetensors` file (no TensorFlow needed) and maps every tensor onto our own `GPTModel`.
#
# ![weight mapping](../figures/ch5_weight_mapping.png)

# %%
from llm_from_scratch.gpt2_weights import load_gpt2_state, load_weights_into_gpt
from llm_from_scratch.model import gpt2_config

state = load_gpt2_state("gpt2-small (124M)")          # downloads 548 MB once, then reads from the cache
print(len(state), "tensors, e.g.", {k: tuple(v.shape) for k, v in list(state.items())[:4]})

NEW_CONFIG = gpt2_config("gpt2-small (124M)")          # context 1024, qkv_bias=True (OpenAI used biases)
gpt = GPTModel(NEW_CONFIG)
load_weights_into_gpt(gpt, state)
gpt.to(device).eval()

torch.manual_seed(123)
token_ids = generate(gpt, text_to_token_ids("Every effort moves you", tokenizer).to(device), max_new_tokens=25,
                     context_size=NEW_CONFIG["context_length"], top_k=50, temperature=1.5)
print(token_ids_to_text(token_ids, tokenizer))

# %% [markdown]
# Same text as printed in the book: the weights landed in the right places. (A wrong transpose or a swapped
# Q/K/V split gives fluent-looking nonsense or garbage, a good bug to try on purpose.)
#
# ## 🐛 Bug zoo

# %%
# Bug 1: passing probabilities instead of logits to cross_entropy (softmax applied twice)
with torch.no_grad():
    lg = gpt(inputs.to(device))
right = torch.nn.functional.cross_entropy(lg.flatten(0, 1), targets.flatten().to(device))
wrong = torch.nn.functional.cross_entropy(torch.softmax(lg, -1).flatten(0, 1), targets.flatten().to(device))
print(f"logits -> {right:.3f} (correct) | probabilities -> {wrong:.3f} (stuck near ln(50257) = 10.825)")

# Bug 2: forgetting to flatten
try:
    torch.nn.functional.cross_entropy(lg, targets.to(device))
except RuntimeError as err:
    print("no flatten:", str(err)[:70])

# Bug 3: loading the weights into a model with qkv_bias=False
try:
    load_weights_into_gpt(GPTModel({**NEW_CONFIG, "qkv_bias": False, "n_layers": 1}), state)
except Exception as err:
    print("qkv_bias=False:", type(err).__name__, str(err)[:60])

# %% [markdown]
# ## 🏋️ Exercises
# **5.1 · How often is "pizza" sampled?** Use `print_sampled_tokens` with temperatures 0.1, 1 and 5.
# <details><summary>Solution</summary>0 times at T ≤ 0.1; 32 times in 1,000 at T = 5 (3.2%; the exact probability is 4.3%).</details>
#
# **5.2 · Play with the knobs.** Which settings for formal/precise text, which for creative text?
# <details><summary>Solution</summary>Precise (reports, code, QA): small top-k (< 10) and T < 1. Creative (brainstorming, fiction): top-k 20–40 and T > 1.</details>
#
# **5.3 · Deterministic `generate`.** Name two settings that make it deterministic.
# <details><summary>Solution</summary><code>temperature=0.0</code> (greedy argmax), or <code>top_k=1</code>.</details>
#
# **5.4 · Continue training** from the checkpoint saved in section 6 for one more epoch.
# <details><summary>Solution</summary>Load model and optimizer states as above, then call <code>train_model_simple(..., num_epochs=1, ...)</code>.</details>
#
# **5.5 · How good is the real GPT-2 on The Verdict?** Compute training and validation loss of `gpt`.
# <details><summary>Solution</summary>Book: training 3.755, validation 3.560: similar, so no sign of memorization (cell below).</details>
#
# **5.6 · Bigger models.** Load `gpt2-medium (355M)` or larger and compare the generated text.
# <details><summary>Solution</summary><code>load_pretrained_gpt2("gpt2-xl (1558M)")</code>: 6.4 GB download; the text becomes noticeably more coherent.</details>

# %%
with torch.no_grad():
    print("5.5  GPT-2 small on The Verdict: train loss", round(calc_loss_loader(train_loader, gpt, device), 4),
          "| val loss", round(calc_loss_loader(val_loader, gpt, device), 4))
print("5.1 ", {T: print_sampled_tokens(softmax_with_temperature(TOY_LOGITS, T))["pizza"] for T in (0.1, 1, 5)},
      "pizza samples out of 1000")

# %% [markdown]
# ## 🧠 Self-test
# <details><summary>1. What loss does a randomly initialized GPT-2 have, and why?</summary>≈ ln(50,257) ≈ 10.8: it spreads probability roughly evenly over the vocabulary.</details>
# <details><summary>2. Why flatten logits and targets before cross_entropy?</summary>It expects (N, classes) and (N,); merging batch and positions gives N = batch × tokens predictions.</details>
# <details><summary>3. What does a growing gap between training and validation loss mean?</summary>Overfitting: the model memorizes the training data instead of generalizing.</details>
# <details><summary>4. Effect of temperature 0.1 vs 5?</summary>0.1 sharpens (almost greedy); 5 flattens (unlikely tokens get sampled).</details>
# <details><summary>5. Two twists when loading OpenAI's weights?</summary>Split c_attn into Q, K, V; transpose Conv1D weights (in, out) into nn.Linear's (out, in). Also qkv_bias=True and context 1024.</details>
# <details><summary>6. Why save the optimizer state?</summary>AdamW keeps per-parameter moment estimates; without them, resumed training starts its adaptive steps from scratch.</details>
#
# ## 🔗 Connect the dots
# - The loss is the bigram model's loss from chapter 1, applied to chapter 4's GPT, fed by chapter 2's loader.
# - Chapters 6 and 7 start from the `gpt` loaded here, not from the overfitted story model.
# - Appendix D upgrades `train_model_simple` with warmup, cosine decay and gradient clipping.
#
# ## 📚 Go deeper
# - Book repo bonus: `ch05/03_bonus_pretraining_on_gutenberg` (pretrain on 60,000 books), `ch05/04_learning_rate_schedulers`,
#   `ch05/05_bonus_hparam_tuning`, `ch05/10_llm-training-speed` (from 12k to 140k tokens/s with standard tricks)
# - `ch05/07_gpt_to_llama` and `ch05/11_qwen3`: the same code, converted step by step into Llama 3.2 and Qwen3
# - Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT): the same model trained at real scale
# - Sebastian Raschka, [*Qwen3 From Scratch*](https://magazine.sebastianraschka.com/p/qwen3-from-scratch)
