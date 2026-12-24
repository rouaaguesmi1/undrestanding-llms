# %% [markdown]
# # 06 · Fine-tuning for classification (Chapter 6)
# *Study notebook for* Build a Large Language Model (From Scratch) *by Sebastian Raschka*
#
# ![roadmap](../figures/roadmap_ch06.png)
#
# | | |
# |---|---|
# | **Book** | Chapter 6, sections 6.1–6.8 |
# | **Summary** | [the chapter as one story](../docs/summaries/6-classification.md), also on [the illustrated scroll](https://rouaaguesmi1.github.io/undrestanding-llms/book.html#ch-6) |
# | **Video** | Raschka's free course, video 6 "Fine-tuning LLMs for classification" (2 h 15 min, [playlist](https://www.youtube.com/playlist?list=PLTKMiZHVd_2IIEsoJrWACkIxLRdfMlw11)) |
# | **Code** | `llm_from_scratch/classifier.py` |
# | **Time** | ~60 min; training ~20 min on a laptop CPU (5.7 min on the book's M3 MacBook Air; `LLMFS_QUICK=1`: 1 epoch) |
#
# ## TL;DR
# 1. **Classification fine-tuning** turns a pretrained LLM into a model that outputs one of a fixed set of labels.
# 2. Data: 747 spam + 747 random non-spam SMS (balanced), split 70/10/20, padded to the longest message (120 tokens).
# 3. Model: GPT-2 small with its 50,257-way output head **replaced by a 2-way head**; everything frozen except the
#    last transformer block, the final LayerNorm and the new head.
# 4. Only the **last token's** output is used: thanks to the causal mask it is the only one that has seen the whole message.
# 5. Result in the book: **95.67 % test accuracy** after 5 epochs (≈6 minutes on a laptop).
#
# ## The idea in plain words
# The pretrained model already "understands" text; we only teach it a new way to *answer*. Instead of scoring
# 50,257 possible next words, it scores two options, "not spam" and "spam", and we train mostly the very top of
# the network to make that call.
#
# ![classifier head](../figures/ch6_classifier_head.png)

# %%
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llm_from_scratch").is_dir())
sys.path.insert(0, str(ROOT))

import os
import time
import pandas as pd
import tiktoken
import torch
from torch.utils.data import DataLoader
from llm_from_scratch.classifier import (SpamDataset, calc_accuracy_loader, calc_loss_loader, classify_review,
                                         create_balanced_dataset, load_spam_dataframe, prepare_spam_splits,
                                         train_classifier_simple)
from llm_from_scratch.generation import generate_text_simple, text_to_token_ids, token_ids_to_text
from llm_from_scratch.gpt2_weights import load_pretrained_gpt2
from llm_from_scratch.paths import CACHE_DIR, FIGURES_DIR, get_device
from llm_from_scratch.plots import plot_curves

QUICK = os.environ.get("LLMFS_QUICK") == "1"
device = get_device(verbose=True)
tokenizer = tiktoken.get_encoding("gpt2")

# %% [markdown]
# ## 1 · Two kinds of fine-tuning (book §6.1)
# | | instruction fine-tuning (chapter 7) | classification fine-tuning (this chapter) |
# |---|---|---|
# | output | free text | one of N labels |
# | data | instruction → response pairs | text → label |
# | flexibility | many tasks | one task |
# | data and compute needs | larger | smaller |
#
# ## 2 · The dataset (book §6.2)

# %%
df = load_spam_dataframe()
print(df["Label"].value_counts())
print(df.head(3))

# %% [markdown]
# 4,825 "ham" vs 747 spam: a model that always says "ham" would be 87% accurate and useless. The book
# **undersamples** ham to 747 (simple and fast; on real projects you might instead weight the loss).

# %%
balanced_df = create_balanced_dataset(df)
print(balanced_df["Label"].value_counts())
paths = prepare_spam_splits()          # shuffles, splits 70/10/20, writes train/validation/test.csv
for name, p in paths.items():
    print(f"{name:10s} {len(pd.read_csv(p)):5d} rows -> {p.name}")

# %% [markdown]
# ## 3 · Data loaders (book §6.3)
# Messages have different lengths; a batch tensor needs one length. Pad every message with `<|endoftext|>`
# (ID 50256) up to the longest training message.

# %%
train_dataset = SpamDataset(paths["train"], tokenizer, max_length=None)
val_dataset = SpamDataset(paths["validation"], tokenizer, max_length=train_dataset.max_length)
test_dataset = SpamDataset(paths["test"], tokenizer, max_length=train_dataset.max_length)
print("max_length:", train_dataset.max_length)

torch.manual_seed(123)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=8, num_workers=0, drop_last=False)
test_loader = DataLoader(test_dataset, batch_size=8, num_workers=0, drop_last=False)
x, y = next(iter(train_loader))
print("input batch:", tuple(x.shape), "| label batch:", tuple(y.shape))
print(f"{len(train_loader)} training batches, {len(val_loader)} validation batches, {len(test_loader)} test batches")

# %% [markdown]
# ## 4 · Start from pretrained GPT-2 (book §6.4)
# Dropout off (`drop_rate=0.0`), as in the book.

# %%
model = load_pretrained_gpt2("gpt2-small (124M)", device=device, drop_rate=0.0)
BASE_CONFIG = model.cfg
text_1 = "Every effort moves you"
print(token_ids_to_text(generate_text_simple(model, text_to_token_ids(text_1, tokenizer).to(device), 15,
                                             BASE_CONFIG["context_length"]), tokenizer))

text_2 = ("Is the following text 'spam'? Answer with 'yes' or 'no':"
          " 'You are a winner you have been specially selected to receive $1000 cash or a $2000 award.'")
print(token_ids_to_text(generate_text_simple(model, text_to_token_ids(text_2, tokenizer).to(device), 23,
                                             BASE_CONFIG["context_length"]), tokenizer))

# %% [markdown]
# Fluent, but it cannot follow the instruction: a base model only continues text. Hence fine-tuning.
#
# ## 5 · Swap the head, freeze the rest (book §6.5)

# %%
for param in model.parameters():
    param.requires_grad = False                    # freeze everything

torch.manual_seed(123)
num_classes = 2
model.out_head = torch.nn.Linear(BASE_CONFIG["emb_dim"], num_classes).to(device)   # new head: trainable by default

for param in model.trf_blocks[-1].parameters():    # unfreeze the last block...
    param.requires_grad = True
for param in model.final_norm.parameters():        # ...and the final LayerNorm
    param.requires_grad = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"trainable: {trainable:,} of {total:,} ({trainable / total:.1%})")

# %%
inputs = torch.tensor(tokenizer.encode("Do you have time")).unsqueeze(0).to(device)
with torch.no_grad():
    outputs = model(inputs)
print("inputs:", inputs.shape, "-> outputs:", outputs.shape, "(one 2-way score per token)")
print("last token's scores:", outputs[:, -1, :])

# %% [markdown]
# ### 🔮 Predict
# Why the **last** row and not the first? (Answer: the figure at the top. Token 1 has only seen itself; the last
# token has attended to the whole message.)
#
# ## 6 · Loss and accuracy before training (book §6.6)

# %%
loaders = {"training": train_loader, "validation": val_loader, "test": test_loader}
torch.manual_seed(123)        # same order as the book: every DataLoader iteration draws from the random generator
with torch.no_grad():
    accs = {name: calc_accuracy_loader(loader, model, device, num_batches=10) for name, loader in loaders.items()}
    losses = {name: calc_loss_loader(loader, model, device, num_batches=5) for name, loader in loaders.items()}
for name in loaders:
    print(f"{name:10s} accuracy {accs[name] * 100:6.2f}% | loss {losses[name]:.3f}")

# %% [markdown]
# Around 50%: coin flipping, as expected from a random new head. Accuracy is what we care about, but it has no
# gradient (argmax is flat), so we train on **cross-entropy** and only *report* accuracy.
#
# ## 7 · Fine-tune (book §6.7)

# %%
start = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
num_epochs = 1 if QUICK else 5
train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
    model, train_loader, val_loader, optimizer, device, num_epochs=num_epochs, eval_freq=50, eval_iter=5)
print(f"Training completed in {(time.time() - start) / 60:.2f} minutes.")

# %%
import matplotlib.pyplot as plt

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
plot_curves([(50 * i + 1) * 8 for i in range(len(train_losses))], {"training": train_losses, "validation": val_losses},
            "examples seen", "loss", "Classification loss", ax=a1)
plot_curves(list(range(1, len(train_accs) + 1)), {"training": train_accs, "validation": val_accs}, "epoch",
            "accuracy (5 batches)", "Accuracy after each epoch", fmt="{:.1%}", ax=a2)
fig.tight_layout()
if not QUICK:
    fig.savefig(FIGURES_DIR / "result_ch6_classifier.png", dpi=110, bbox_inches="tight")

# %% [markdown]
# ## 8 · Final accuracy on the full splits (book §6.7)

# %%
with torch.no_grad():
    for name, loader in [("training", train_loader), ("validation", val_loader), ("test", test_loader)]:
        print(f"{name:10s} accuracy: {calc_accuracy_loader(loader, model, device) * 100:.2f}%")

# %% [markdown]
# Book: 97.21% / 97.32% / 95.67%. Small differences come from hardware-dependent floating point. Validation
# and test are close to training: little overfitting.
#
# ## 9 · Use it (book §6.8)

# %%
for text in ["You are a winner you have been specially selected to receive $1000 cash or a $2000 award.",
             "Hey, just wanted to check if we're still on for dinner tonight? Let me know!",
             "URGENT! Your mobile number has won a free cruise. Call 09061701461 to claim now.",
             "Can you pick up some milk on your way home?"]:
    print(f"{classify_review(text, model, tokenizer, device, max_length=train_dataset.max_length):9s} <- {text}")

torch.save(model.state_dict(), CACHE_DIR / "review_classifier.pth")
print("saved to", CACHE_DIR / "review_classifier.pth")

# %% [markdown]
# ## 🐛 Bug zoo
# - **Reading the first token** (`[:, 0, :]`) instead of the last: it has seen only one token → test accuracy
#   drops to ~75% (book exercise 6.3).
# - **Forgetting to freeze**: not a crash, but training gets much slower and needs more memory.
# - **Different `max_length` for train and test**: the last position then means something different between
#   training and evaluation. Always reuse `train_dataset.max_length`.
# - **Printed-book typo**: `classify_review` reads `pos_emb.weight.shape[1]` (the embedding size) where the
#   context length `shape[0]` is meant; fixed in `classifier.py`.

# %%
# Demonstration of the first-token pitfall without retraining: how much context does each position see?
for pos, name in [(0, "first"), (-1, "last")]:
    seen = 1 if pos == 0 else train_dataset.max_length
    print(f"{name} token has attended to {seen} of {train_dataset.max_length} positions")

# %% [markdown]
# ## 🏋️ Exercises
# **6.1 · Pad to the full context.** Use `max_length=1024` for all three datasets. Better or worse?
# <details><summary>Solution</summary>Worse: 78.33% test accuracy in the book. The real message becomes a small island in a sea of padding tokens.</details>
#
# **6.2 · Fine-tune everything.** Skip the freezing step.
# <details><summary>Solution</summary>Slightly better (96.67% vs 95.67%) but ~10× more trainable parameters and slower.</details>
#
# **6.3 · First vs last token.** Replace `[:, -1, :]` by `[:, 0, :]` everywhere.
# <details><summary>Solution</summary>Much worse: 75.00%. The first token cannot see the rest of the message.</details>
#
# ## 🧠 Self-test
# <details><summary>1. Why balance the dataset?</summary>With 87% ham, always answering "ham" scores 87%: the model could look good while learning nothing.</details>
# <details><summary>2. What exactly is replaced in the model?</summary>out_head: Linear(768 → 50,257) becomes Linear(768 → 2).</details>
# <details><summary>3. Which parameters are trained?</summary>The last transformer block, the final LayerNorm and the new head (≈7.1M of 124.4M).</details>
# <details><summary>4. Why the last token?</summary>The causal mask lets only the last position attend to the whole input.</details>
# <details><summary>5. Why train on cross-entropy but report accuracy?</summary>Accuracy is not differentiable; cross-entropy is a smooth proxy that pushes the right class's probability up.</details>
#
# ## 🔗 Connect the dots
# - Reuses chapter 5's weight loading and chapter 4's `GPTModel` unchanged, except the head.
# - Appendix E trains the same classifier with LoRA: 2.7M trainable parameters and 98% test accuracy in the book.
#
# ## 📚 Go deeper
# - Book repo bonus: `ch06/02_bonus_additional-experiments` (which layers to train, padding, LoRA, model size) and
#   `ch06/03_bonus_imdb-classification` (50k movie reviews; compares with BERT-style models)
# - Raschka, [*LoRA and DoRA from scratch*](https://magazine.sebastianraschka.com/p/lora-and-dora-from-scratch) (also uses this classifier)
