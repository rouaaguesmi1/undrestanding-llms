# %% [markdown]
# # 08 · Bells and whistles for the training loop (Appendix D)
# *Study notebook for* Build a Large Language Model (From Scratch) *by Sebastian Raschka*
#
# ![roadmap](../figures/roadmap_appD.png)
#
# | | |
# |---|---|
# | **Book** | Appendix D, sections D.1–D.4 |
# | **Summary** | [the chapter as one story](../docs/summaries/D-training-loop.md), also on [the illustrated scroll](https://rouaaguesmi1.github.io/undrestanding-llms/book.html#ch-D) |
# | **Code** | `llm_from_scratch/train_extras.py` |
# | **Time** | ~40 min; training ~6–10 min on a laptop CPU (`LLMFS_QUICK=1`: 2 epochs) |
#
# ## TL;DR
# 1. **Learning-rate warmup**: start with tiny steps and grow linearly to the peak; random early gradients are wild.
# 2. **Cosine decay**: after warmup, lower the learning rate along a half cosine so training settles.
# 3. **Gradient clipping**: if the gradient vector is longer than `max_norm`, shrink it to that length (same
#    direction). Protects against rare huge updates.
# 4. All three are standard in LLM pretraining. Together they make training **more stable**, not magically better
#    on a tiny dataset.
#
# ## The idea in plain words
# Learning rate = step size when walking downhill in fog. Take careful small steps while you have no idea where you
# are (warmup), stride confidently once oriented, and slow down as you approach the valley floor (decay). If a
# single step would send you flying off a cliff, cap its length (clipping).

# %%
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llm_from_scratch").is_dir())
sys.path.insert(0, str(ROOT))

import math
import os
import time
import tiktoken
import torch
import matplotlib.pyplot as plt
from llm_from_scratch.data import create_dataloader_v1, load_the_verdict
from llm_from_scratch.model import GPT_CONFIG_124M, GPTModel
from llm_from_scratch.paths import FIGURES_DIR, get_device
from llm_from_scratch.plots import plot_curves
from llm_from_scratch.train import calc_loss_batch
from llm_from_scratch.train_extras import find_highest_gradient, lr_at_step, train_model

QUICK = os.environ.get("LLMFS_QUICK") == "1"
device = get_device(verbose=True)

# %% [markdown]
# ## 0 · Same setup as chapter 5 (the book's order, so the numbers match)

# %%
GPT_CONFIG_TRAIN = {**GPT_CONFIG_124M, "context_length": 256}     # chapter 5's shortened context
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_TRAIN).to(device)
model.eval()

text_data = load_the_verdict()
split_idx = int(0.90 * len(text_data))
torch.manual_seed(123)
train_loader = create_dataloader_v1(text_data[:split_idx], batch_size=2, max_length=256, stride=256,
                                    drop_last=True, shuffle=True, num_workers=0)
val_loader = create_dataloader_v1(text_data[split_idx:], batch_size=2, max_length=256, stride=256,
                                  drop_last=False, shuffle=False, num_workers=0)
print(len(train_loader), "training batches per epoch,", len(val_loader), "validation batch(es)")

# %% [markdown]
# ## 1 · Linear warmup (book §D.1)
# The book's illustration: 15 epochs, a learning rate that starts at 0.0001 and peaks at 0.01, with 20% of all
# steps used for warmup. (The book's text says "20 warmup steps" in places, left over from an earlier
# `warmup_steps = 20` line; the code it runs gives **27**.)

# %%
n_epochs, initial_lr, peak_lr = 15, 0.0001, 0.01
total_steps = len(train_loader) * n_epochs
warmup_steps = int(0.2 * total_steps)
print("total steps:", total_steps, "| warmup steps:", warmup_steps)

# %% [markdown]
# A loop **template**: the LR is written into the optimizer at every step. A real loop would also compute the loss,
# call `backward()` and `optimizer.step()`; they are left out so only the schedule is visible.

# %%
optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.1)
lr_increment = (peak_lr - initial_lr) / warmup_steps
global_step, track_lrs = -1, []
for epoch in range(n_epochs):
    for input_batch, target_batch in train_loader:
        optimizer.zero_grad()
        global_step += 1
        lr = initial_lr + global_step * lr_increment if global_step < warmup_steps else peak_lr
        for param_group in optimizer.param_groups:      # this is how you change the LR mid-training
            param_group["lr"] = lr
        track_lrs.append(optimizer.param_groups[0]["lr"])
warmup_only = track_lrs

# %% [markdown]
# ## 2 · Cosine decay (book §D.2)
# After warmup: `lr = min_lr + (peak_lr − min_lr) · ½ · (1 + cos(π · progress))`, where `progress` goes from 0 to 1.
#
# ### 🔮 Predict
# What is the learning rate exactly halfway through the decay phase? (cos(π/2) = 0, so it is the midpoint between
# peak and min: (0.01 + 0.00001) / 2 ≈ 0.005.)

# %%
min_lr = 0.1 * initial_lr
global_step, track_lrs = -1, []
for epoch in range(n_epochs):
    for input_batch, target_batch in train_loader:
        optimizer.zero_grad()
        global_step += 1
        if global_step < warmup_steps:
            lr = initial_lr + global_step * lr_increment
        else:
            progress = (global_step - warmup_steps) / (total_steps - warmup_steps)
            lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        track_lrs.append(optimizer.param_groups[0]["lr"])

# the packaged one-liner computes the same schedule
assert all(abs(lr - lr_at_step(s, total_steps, warmup_steps, peak_lr, initial_lr, min_lr)) < 1e-12
           for s, lr in enumerate(track_lrs))
plot_curves(list(range(total_steps)), {"warmup, then constant (D.1)": warmup_only,
                                       "warmup + cosine decay (D.2)": track_lrs},
            "training step", "learning rate", "Two learning-rate schedules (book §D.1–D.2 settings)", fmt="{:.5f}");

# %% [markdown]
# ![LR schedule](../figures/appD_lr_schedule.png)
#
# ## 3 · Gradient clipping (book §D.3)
# The **L2 norm** of a gradient is the length of all its numbers taken together: √(Σ g²). The book's 2 × 2 example:

# %%
G = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
norm = torch.sqrt((G ** 2).sum())
print("‖G‖₂ =", norm.item())                              # √(1 + 4 + 4 + 16) = 5
print("clipped to max_norm = 1:\n", G * (1.0 / norm))      # every entry × 1/5; direction unchanged

# %% [markdown]
# ![gradient clipping](../figures/appD_grad_clipping.png)
#
# Now on a real model. `clip_grad_norm_` treats **all gradients of all parameters as one long vector** (it does not
# clip each value separately). The book uses the batch left over from the loops above, so we do too.

# %%
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_TRAIN).to(device)
loss = calc_loss_batch(input_batch, target_batch, model, device)
loss.backward()
print("largest gradient before clipping:", find_highest_gradient(model))

total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # returns the norm BEFORE clipping
print(f"total gradient norm before clipping: {total_norm:.4f} → every gradient × {1.0 / total_norm:.4f}")
print("largest gradient after clipping: ", find_highest_gradient(model))

# %% [markdown]
# Book: `tensor(0.0411)` → `tensor(0.0185)`. The ratio 0.0185 / 0.0411 ≈ 0.45 = 1 / ‖g‖, so this batch's total
# norm was about 2.2.
#
# ## 4 · The upgraded training function (book §D.4)
# `train_model` = chapter 5's `train_model_simple` + the schedule + clipping (`llm_from_scratch/train_extras.py`).
# Two differences from the printed book, both explained in the code:
# - **Clipping from the first step after warmup** (`>=`). The printed `>` skips step 27. That one extra clipped
#   step changes the run from step 30 on: ours ends at 0.035 / 6.937 instead of the book's 0.041 / 6.915. Pass
#   `book_clipping=True` to restore the printed `>`: that run matches the book's log digit for digit (we checked).
# - **The peak learning rate**: the book writes `peak_lr = 5e-4` but never passes it to `AdamW`, so `train_model`
#   reads AdamW's default `lr = 0.001` as the peak. We keep that so the run matches the book's, and we say so here.

# %%
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_TRAIN).to(device)
optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.1)     # lr defaults to 0.001 → the peak
tokenizer = tiktoken.get_encoding("gpt2")
n_epochs = 2 if QUICK else 15

start = time.time()
train_losses, val_losses, tokens_seen, lrs = train_model(
    model, train_loader, val_loader, optimizer, device, n_epochs=n_epochs, eval_freq=5, eval_iter=1,
    start_context="Every effort moves you", tokenizer=tokenizer,
    warmup_steps=int(0.2 * len(train_loader) * n_epochs), initial_lr=1e-5, min_lr=1e-5)
print(f"Training completed in {(time.time() - start) / 60:.2f} minutes.")

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
plot_curves(list(range(len(lrs))), {"learning rate": lrs}, "training step", "learning rate",
            "The schedule train_model used", fmt="{:.6f}", ax=a1)
plot_curves([5 * i for i in range(len(train_losses))], {"training loss": train_losses, "validation loss": val_losses},
            "training step", "loss", "Losses with warmup, cosine decay and clipping", ax=a2)
fig.tight_layout()
if not QUICK:
    fig.savefig(FIGURES_DIR / "result_appD_training.png", dpi=110, bbox_inches="tight")

# %% [markdown]
# Book: `Ep 1 (Iter 000000): Train loss 10.934, Val loss 10.939` … `Ep 15 (Iter 000130): Train loss 0.041,
# Val loss 6.915`; ours, with the clipping fix: 0.035 / 6.937. On 5,000 tokens the model still memorizes the story (training loss → 0, validation loss stays
# high). These techniques shine on long runs over big datasets, where a single bad step can derail days of compute.
#
# ## 🐛 Bug zoo
# - **Setting the LR once** before the loop: a schedule must be written into `optimizer.param_groups` every step.
# - **Clipping before `loss.backward()`**: there are no new gradients yet, so nothing is clipped.
# - **Clipping after `optimizer.step()`**: too late, the update already happened.
# - **`warmup_steps = 0`** in the book's loop: `lr_increment = … / warmup_steps` divides by zero.
#   (`lr_at_step` never computes the increment then, so it handles 0.)
# - **Forgetting the peak**: the optimizer's `lr` *is* the peak in `train_model`. Pass `lr=` to `AdamW`.
#
# ## 🏋️ Exercises
# 1. Pass the book's intended `lr=5e-4` to `AdamW` and rerun. Is the validation loss better or worse?
# 2. Record the total gradient norm at every step (it is the return value of `clip_grad_norm_`) and plot it.
#    When is it above 1.0?
# 3. Compare against `train_model_simple` (notebook 05) on the same data and epochs. Which reaches the lower
#    validation loss? Why might the difference be small here?
#
# <details><summary>Hints and solutions</summary>
#
# 1. One-line change: `torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)`. A smaller peak usually
#    gives a gentler curve. On this tiny dataset both runs overfit, so compare the *minimum* validation loss.
# 2. Copy `train_model` and replace the clipping line with
#    `norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item())` (clip at every step to
#    observe the norm; use `float("inf")` as `max_norm` to observe without clipping). The norms are largest early on.
# 3. Both overfit 5,000 tokens within a few epochs. The schedule matters most when the data is far larger than what
#    the model can memorize.
# </details>
#
# ## 🧠 Self-test
# <details><summary>1. Why warm up?</summary>At initialization gradients are large and noisy. Small early steps avoid destabilizing updates (and give Adam's running averages time to settle).</details>
# <details><summary>2. Where does cosine decay end?</summary>At min_lr when progress = 1 (cos π = −1).</details>
# <details><summary>3. What does clip_grad_norm_(params, 1.0) do to gradients whose total norm is 5?</summary>Multiplies every gradient by 1/5: same direction, total norm 1. If the norm is already ≤ 1, nothing changes.</details>
# <details><summary>4. Where in the loop does clipping go?</summary>After loss.backward(), before optimizer.step().</details>
# <details><summary>5. Is the norm computed per tensor or over all parameters?</summary>Over all parameters together, as one long vector.</details>
#
# ## 🔗 Connect the dots
# - Drop-in replacement for chapter 5's `train_model_simple`; the same three additions work for chapters 6 and 7.
# - Large open models such as Llama, OLMo and Qwen report a warmup-plus-decay schedule and gradient clipping
#   (often at 1.0) in their technical reports.
#
# ## 📚 Go deeper
# - Book repository bonus folders: `ch05/04_learning_rate_schedulers` and `ch05/05_bonus_hparam_tuning`
# - Loshchilov & Hutter, [*SGDR: Stochastic Gradient Descent with Warm Restarts*](https://arxiv.org/abs/1608.03983)
#   (cosine schedules)
# - Loshchilov & Hutter, [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) (AdamW)
# - Pascanu, Mikolov & Bengio, [*On the difficulty of training recurrent neural networks*](https://arxiv.org/abs/1211.5063)
#   (where gradient-norm clipping comes from)
