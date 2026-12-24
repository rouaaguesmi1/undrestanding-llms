# %% [markdown]
# # 09 · Parameter-efficient fine-tuning with LoRA (Appendix E)
# *Study notebook for* Build a Large Language Model (From Scratch) *by Sebastian Raschka*
#
# ![roadmap](../figures/roadmap_appE.png)
#
# | | |
# |---|---|
# | **Book** | Appendix E, sections E.1–E.5 |
# | **Summary** | [the chapter as one story](../docs/summaries/E-lora.md), also on [the illustrated scroll](https://rouaaguesmi1.github.io/undrestanding-llms/book.html#ch-E) |
# | **Code** | `llm_from_scratch/lora.py` |
# | **Time** | ~45 min; training ~40 min on a laptop CPU (12 min on the book's M3 MacBook Air; `LLMFS_QUICK=1`: 1 epoch) |
#
# ## TL;DR
# 1. Fine-tuning changes a weight matrix W by some ΔW. **LoRA** assumes ΔW is **low-rank** and learns it as the
#    product of two thin matrices: ΔW = A·B with A: (768 × r) and B: (r × 768), r = 16.
# 2. W stays **frozen**; only A and B train. For GPT-2 small: **2.67M trainable** parameters instead of 124M (2.1%).
# 3. B starts at **zero**, so at step 0 the model is exactly the pretrained model.
# 4. After training, A·B can be **merged** into W, so inference costs nothing extra.
# 5. Book result on the spam task: **98.00% test accuracy** (chapter 6, training the last block: 95.67%).
#
# ## The idea in plain words
# Instead of repainting a whole mural to change its mood, lay a thin transparent sheet over it and paint on that.
# The sheet is cheap to store (you can keep one per task), easy to remove, and the original mural never changes.
#
# ![LoRA](../figures/appE_lora.png)

# %%
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llm_from_scratch").is_dir())
sys.path.insert(0, str(ROOT))

import inspect
import os
import time
import tiktoken
import torch
from torch.utils.data import DataLoader
from llm_from_scratch.classifier import SpamDataset, calc_accuracy_loader, prepare_spam_splits, train_classifier_simple
from llm_from_scratch.generation import generate_text_simple, text_to_token_ids, token_ids_to_text
from llm_from_scratch.gpt2_weights import load_pretrained_gpt2
from llm_from_scratch.lora import LinearWithLoRA, LoRALayer, lora_parameter_count, replace_linear_with_lora
from llm_from_scratch.paths import FIGURES_DIR, get_device
from llm_from_scratch.plots import plot_curves

QUICK = os.environ.get("LLMFS_QUICK") == "1"
device = get_device(verbose=True)
tokenizer = tiktoken.get_encoding("gpt2")


def trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def accuracies(num_batches=None):
    for name, loader in [("Training", train_loader), ("Validation", val_loader), ("Test", test_loader)]:
        print(f"{name} accuracy: {calc_accuracy_loader(loader, model, device, num_batches=num_batches) * 100:.2f}%")


# %% [markdown]
# ## 1 · Same data as chapter 6 (book §E.2)

# %%
paths = prepare_spam_splits()
train_dataset = SpamDataset(paths["train"], tokenizer, max_length=None)
val_dataset = SpamDataset(paths["validation"], tokenizer, max_length=train_dataset.max_length)
test_dataset = SpamDataset(paths["test"], tokenizer, max_length=train_dataset.max_length)
torch.manual_seed(123)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=8, num_workers=0, drop_last=False)
test_loader = DataLoader(test_dataset, batch_size=8, num_workers=0, drop_last=False)
print(len(train_loader), "training batches,", len(val_loader), "validation,", len(test_loader), "test")

# %% [markdown]
# ## 2 · Same model as chapter 6, with a fresh 2-class head (book §E.3)

# %%
model = load_pretrained_gpt2("gpt2-small (124M)", device=device, drop_rate=0.0)
token_ids = generate_text_simple(model, text_to_token_ids("Every effort moves you", tokenizer).to(device),
                                 max_new_tokens=15, context_size=1024)
print(token_ids_to_text(token_ids, tokenizer))            # sanity check: the weights loaded correctly

torch.manual_seed(123)
model.out_head = torch.nn.Linear(in_features=768, out_features=2)
model.to(device)
torch.manual_seed(123)
accuracies(num_batches=10)                                 # book: 46.25% / 45.00% / 48.75%

# %% [markdown]
# ## 3 · The LoRA layer (book §E.4)

# %%
print(inspect.getsource(LoRALayer))
print(inspect.getsource(LinearWithLoRA))

# %% [markdown]
# ### 🔮 Predict
# How many trainable parameters does LoRA with r = 16 add to one 768 × 768 matrix? To one 768 × 3,072 matrix?
# And in total, for GPT-2 small with the 2-class head? Write your answers down before running the next cells.

# %%
print(f"Total trainable parameters before: {trainable(model):,}")
for param in model.parameters():
    param.requires_grad = False                 # freeze first...
print(f"Total trainable parameters after: {trainable(model):,}")

replace_linear_with_lora(model, rank=16, alpha=16)   # ...then add the (trainable) LoRA paths
model.to(device)
print(f"Total trainable LoRA parameters: {trainable(model):,}")

# %%
attn, ff = lora_parameter_count(768, 768, 16), lora_parameter_count(768, 3072, 16)
per_block = 4 * attn + 2 * ff                    # W_query, W_key, W_value, out_proj + the two feed-forward Linears
head = lora_parameter_count(768, 2, 16)
print(f"one 768×768 matrix: {attn:,} | one 768×3072 matrix: {ff:,} | per block: {per_block:,}")
print(f"12 blocks × {per_block:,} + head {head:,} = {12 * per_block + head:,}")
print(model.trf_blocks[0].att)

# %% [markdown]
# Notice what is **not** in that count: the new head's own 768 × 2 + 2 = 1,538 weights. We froze *everything*,
# including the brand-new head, before wrapping, so the head's weights stay at their random initialization and only
# its LoRA path trains. The classifier still learns, because that LoRA path is itself a trainable 768 → 2 projection.

# %%
print({name: p.numel() for name, p in model.out_head.named_parameters() if p.requires_grad})

# %% [markdown]
# **B = 0 means nothing changed yet**: the accuracies must be identical to the ones before LoRA.

# %%
torch.manual_seed(123)
accuracies(num_batches=10)

# %% [markdown]
# ## 4 · Fine-tune with LoRA (book §E.5)
# Gradients now flow back through all 12 blocks (every layer has a LoRA path), so each step costs more compute than
# chapter 6's last-block training. It still needs far less memory than full fine-tuning: AdamW keeps two state
# values per *trainable* parameter, 2.7M instead of 124M.
#
# (The book's listing E.7 passes `tokenizer=tokenizer` to `train_classifier_simple`, but chapter 6 defines that
# function without a `tokenizer` parameter, so the call raises a `TypeError`. We leave it out.)

# %%
start = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
num_epochs = 1 if QUICK else 5
train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
    model, train_loader, val_loader, optimizer, device, num_epochs=num_epochs, eval_freq=50, eval_iter=5)
print(f"Training completed in {(time.time() - start) / 60:.2f} minutes.")

# %%
plot_curves([(50 * i + 1) * 8 for i in range(len(train_losses))], {"training": train_losses, "validation": val_losses},
            "examples seen", "loss", "LoRA fine-tuning (r = 16, α = 16): spam classifier",
            path=None if QUICK else FIGURES_DIR / "result_appE_lora_loss.png");

# %%
accuracies()

# %% [markdown]
# Book: 100.00% / 96.64% / 98.00%, after "Training completed in 12.10 minutes" on a laptop. Our run: 99.71% /
# 97.99% / 96.00%. Its log matches the book's to every printed digit through step 150; at step 200 the training
# loss reads 0.007 instead of 0.008, and the runs drift apart from there. The likely cause is floating-point
# rounding (the book ran on Apple silicon, we on an Intel CPU), amplified by training: a code difference would show
# from the first steps. Two points on a 300-message test set is six messages.
#
# ## 5 · Bonus: merge LoRA into the weights for deployment
# `nn.Linear` computes `x @ W.T + b`. With LoRA it computes `x @ W.T + b + α · x @ A @ B`. Both terms are linear in
# x, so they combine into **one** weight: `W_merged = W + α · (A @ B).T`. That is an ordinary Linear layer again,
# with no extra inference cost.

# %%
layer = model.trf_blocks[0].att.W_query                   # a LinearWithLoRA
merged = torch.nn.Linear(768, 768, bias=layer.linear.bias is not None).to(device)
with torch.no_grad():
    merged.weight.copy_(layer.linear.weight + layer.lora.alpha * (layer.lora.A @ layer.lora.B).T)
    if layer.linear.bias is not None:
        merged.bias.copy_(layer.linear.bias)
    x = torch.randn(2, 5, 768, device=device)
    print("merged layer == LoRA layer:", torch.allclose(merged(x), layer(x), rtol=1e-4, atol=1e-4))
    delta = layer.lora.alpha * (layer.lora.A @ layer.lora.B)
    print("rank of the learned update:", torch.linalg.matrix_rank(delta).item(), "(at most r = 16)")
    print(f"size of the update relative to W: {delta.norm() / layer.linear.weight.norm():.4f}")

# %% [markdown]
# The update has rank ≤ 16 and is small compared with W. That is the LoRA bet: adapting a pretrained model needs
# only a few directions of change.
#
# ## A note on scaling: α vs α / r
# This book multiplies the LoRA output by `alpha`. The LoRA paper and the Hugging Face PEFT library multiply by
# `alpha / rank`. With r = 16 and α = 16, the book's update is 16× larger than PEFT's with the same numbers, so
# translate hyperparameters with care when switching conventions.
#
# ## 🐛 Bug zoo
# - **Initializing B randomly**: the model starts away from the pretrained one, and early training is wasted
#   undoing the damage.
# - **Forgetting to freeze** before `replace_linear_with_lora`: everything trains, so LoRA saves nothing.
# - **Freezing after** the replacement: A and B get frozen too, so nothing trains (0 trainable parameters).
# - **Merging with the wrong orientation**: `nn.Linear` stores W as (out, in), so the update is `(A @ B).T`.
#
# ## 🏋️ Exercises
# 1. Try r = 8 and r = 32 (keep α = r). How do the trainable count, training time and test accuracy change?
# 2. Make the classification head fully trainable (set `requires_grad = True` on `model.out_head.linear`'s
#    parameters after the replacement). Does accuracy improve?
# 3. Apply LoRA only to the attention matrices (skip the feed-forward Linears). How many parameters remain?
#
# <details><summary>Hints and solutions</summary>
#
# 1. Trainable parameters scale linearly with r: about 1.33M at r = 8 and 5.33M at r = 32. On this easy task the
#    accuracy barely changes; the training time grows slowly.
# 2. `for p in model.out_head.linear.parameters(): p.requires_grad = True` adds 1,538 parameters. Expect a small
#    change at most.
# 3. Write a variant of `replace_linear_with_lora` that only wraps modules named `W_query`, `W_key`, `W_value` and
#    `out_proj`: 12 × 4 × 24,576 = 1,179,648, plus the head's 12,320 if you wrap it too.
# </details>
#
# ## 🧠 Self-test
# <details><summary>1. What is "low-rank" about LoRA?</summary>ΔW = A·B has rank at most r (16), far below 768: the update lives in a small subspace.</details>
# <details><summary>2. Why initialize B to zero?</summary>So A·B = 0 at the start: training begins from the exact pretrained model (identical accuracies before and after wrapping).</details>
# <details><summary>3. Trainable parameters for one 768×768 matrix with r = 16?</summary>768·16 + 16·768 = 24,576 (vs 589,824 for full fine-tuning).</details>
# <details><summary>4. Does LoRA slow down inference?</summary>Not if you merge α·(A·B)ᵀ into W after training.</details>
# <details><summary>5. Why can training with LoRA be slower per step than chapter 6's approach?</summary>Gradients must flow back through all 12 blocks to reach their LoRA matrices; chapter 6 stopped at the last block.</details>
# <details><summary>6. Practical advantage beyond memory?</summary>One small adapter per task (a few MB) on top of one shared base model.</details>
#
# ## 🔗 Connect the dots
# - Same data, model and loop as chapter 6. Only *which* parameters train changes.
# - Exercise 7.4 applies the same three steps (freeze, replace, train) to instruction fine-tuning.
#
# ## 📚 Go deeper
# - Hu et al., [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685)
# - Dettmers et al., [*QLoRA: Efficient Finetuning of Quantized LLMs*](https://arxiv.org/abs/2305.14314): LoRA on a
#   4-bit quantized base model
# - Liu et al., [*DoRA: Weight-Decomposed Low-Rank Adaptation*](https://arxiv.org/abs/2402.09353), and Raschka's
#   from-scratch walkthrough of LoRA and DoRA in his *Ahead of AI* magazine
