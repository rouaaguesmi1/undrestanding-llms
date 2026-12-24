# %% [markdown]
# # 07 · Fine-tuning to follow instructions (Chapter 7)
# *Study notebook for* Build a Large Language Model (From Scratch) *by Sebastian Raschka*
#
# ![roadmap](../figures/roadmap_ch07.png)
#
# | | |
# |---|---|
# | **Book** | Chapter 7, sections 7.1–7.9 |
# | **Summary** | [the chapter as one story](../docs/summaries/7-instructions.md), also on [the illustrated scroll](https://rouaaguesmi1.github.io/undrestanding-llms/book.html#ch-7) |
# | **Video** | Raschka's free course, video 7 "Instruction fine-tuning" (1 h 46 min, [playlist](https://www.youtube.com/playlist?list=PLTKMiZHVd_2IIEsoJrWACkIxLRdfMlw11)) |
# | **Code** | `llm_from_scratch/instruct.py` |
# | **Time** | ~75 min; fine-tuning ~10–20 min on a laptop CPU with GPT-2 small (`LLMFS_QUICK=1` for a short run) |
#
# ## TL;DR
# 1. **Instruction fine-tuning** = keep training the pretrained model with the *same next-token loss*, but on
#    examples written as **instruction → response** in a fixed **prompt template** (Alpaca style).
# 2. Batching needs a **custom collate function**: pad each batch to its longest example, shift targets by one, and
#    mark padding with **−100** so the loss ignores it (keeping one `<|endoftext|>` so the model learns to stop).
# 3. After 2 epochs on 935 examples the model answers instructions instead of rambling.
# 4. Free-text answers are hard to score automatically; the book uses a bigger LLM (**Llama 3 via Ollama**) as a judge.
#
# ## The idea in plain words
# A base model is a brilliant autocomplete that has never been asked a question. We show it ~1,000 short
# "question → good answer" transcripts, all in the same format. It picks up the pattern: after
# `### Response:` comes an answer, then an end-of-text token.
#
# > **Model size.** The book fine-tunes GPT-2 *medium* (355M, 1.5 GB download, ~3× slower). This notebook defaults
# > to GPT-2 *small* so it runs on any laptop; set `LLMFS_CH7_MODEL="gpt2-medium (355M)"` for the book's setup.
# > Small gives noticeably weaker answers.

# %%
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llm_from_scratch").is_dir())
sys.path.insert(0, str(ROOT))

import json
import os
import time
from functools import partial

import tiktoken
import torch
from torch.utils.data import DataLoader
from llm_from_scratch.generation import generate, text_to_token_ids, token_ids_to_text
from llm_from_scratch.gpt2_weights import load_pretrained_gpt2
from llm_from_scratch.instruct import (InstructionDataset, custom_collate_fn, extract_response, format_input,
                                       format_response, generate_model_scores, load_instruction_data,
                                       ollama_is_running, split_instruction_data)
from llm_from_scratch.paths import DATA_DIR, FIGURES_DIR, get_device
from llm_from_scratch.plots import plot_curves
from llm_from_scratch.train import calc_loss_loader, train_model_simple

QUICK = os.environ.get("LLMFS_QUICK") == "1"
CHOOSE_MODEL = os.environ.get("LLMFS_CH7_MODEL", "gpt2-small (124M)")
device = get_device(verbose=True)
tokenizer = tiktoken.get_encoding("gpt2")

# %% [markdown]
# ## 1 · The dataset (book §7.2)

# %%
data = load_instruction_data()
print("entries:", len(data))
print(json.dumps(data[50], indent=1))
print(json.dumps(data[999], indent=1))

# %% [markdown]
# ![prompt formats](../figures/ch7_prompt_formats.png)

# %%
print(format_input(data[50]) + format_response(data[50]))
print("\n--- an entry without input ---\n")
print(format_input(data[999]) + format_response(data[999]))

train_data, val_data, test_data = split_instruction_data(data)
print(f"\ntrain {len(train_data)} | validation {len(val_data)} | test {len(test_data)}")

# %% [markdown]
# ## 2 · Batching with a custom collate function (book §7.3)
# ![collate](../figures/ch7_collate.png)

# %%
inputs, targets = custom_collate_fn(([0, 1, 2, 3, 4], [5, 6], [7, 8, 9]))
print("inputs:\n", inputs)
print("targets:\n", targets)

# %% [markdown]
# ### 🔮 Predict
# Logits `[[-1, 1], [-0.5, 1.5]]` with targets `[0, 1]` give a loss of 1.1269. Add a third row `[-0.5, 1.5]`
# whose target is `-100`. What is the loss now?

# %%
logits_2 = torch.tensor([[-1.0, 1.0], [-0.5, 1.5], [-0.5, 1.5]])
print(torch.nn.functional.cross_entropy(logits_2[:2], torch.tensor([0, 1])))
print(torch.nn.functional.cross_entropy(logits_2, torch.tensor([0, 1, 1])))
print(torch.nn.functional.cross_entropy(logits_2, torch.tensor([0, 1, -100])), "<- -100 is simply skipped")

# %% [markdown]
# ## 3 · Data loaders (book §7.4)

# %%
customized_collate_fn = partial(custom_collate_fn, device=device, allowed_max_length=1024)
torch.manual_seed(123)
train_loader = DataLoader(InstructionDataset(train_data, tokenizer), batch_size=8, collate_fn=customized_collate_fn,
                          shuffle=True, drop_last=True, num_workers=0)
val_loader = DataLoader(InstructionDataset(val_data, tokenizer), batch_size=8, collate_fn=customized_collate_fn,
                        shuffle=False, drop_last=False, num_workers=0)
print("first batch shapes:", [tuple(x.shape) for x, _ in list(train_loader)[:5]], "... (length varies per batch)")

# %% [markdown]
# ## 4 · Load the pretrained model (book §7.5)

# %%
model = load_pretrained_gpt2(CHOOSE_MODEL, device=device, drop_rate=0.0)
BASE_CONFIG = model.cfg
torch.manual_seed(123)
input_text = format_input(val_data[0])
token_ids = generate(model, text_to_token_ids(input_text, tokenizer).to(device), max_new_tokens=35,
                     context_size=BASE_CONFIG["context_length"], eos_id=50256)
print(input_text)
print("--- before fine-tuning, the model continues with: ---")
print(extract_response(token_ids_to_text(token_ids, tokenizer), input_text))

# %% [markdown]
# ## 5 · Fine-tune (book §7.6)
# The training loop is chapter 5's `train_model_simple`, unchanged. Only the data is different.

# %%
model.to(device)
torch.manual_seed(123)
with torch.no_grad():
    print("initial training loss:", calc_loss_loader(train_loader, model, device, num_batches=5))
    print("initial validation loss:", calc_loss_loader(val_loader, model, device, num_batches=5))

# %%
start = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.1)
num_epochs = 1 if QUICK else 2
train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device, num_epochs=num_epochs, eval_freq=5, eval_iter=5,
    start_context=format_input(val_data[0]), tokenizer=tokenizer)
print(f"Training completed in {(time.time() - start) / 60:.2f} minutes.")

# %%
plot_curves([5 * i for i in range(len(train_losses))], {"training loss": train_losses, "validation loss": val_losses},
            "training step", "loss", f"Instruction fine-tuning {CHOOSE_MODEL}",
            path=None if QUICK else FIGURES_DIR / "result_ch7_instruction_loss.png");

# %% [markdown]
# ## 6 · Read the answers (book §7.7)

# %%
model.eval()
for entry in test_data[:3]:
    input_text = format_input(entry)
    token_ids = generate(model, text_to_token_ids(input_text, tokenizer).to(device), max_new_tokens=256,
                         context_size=BASE_CONFIG["context_length"], eos_id=50256)
    print(input_text)
    print(f"\nCorrect response:\n>> {entry['output']}")
    print(f"\nModel response:\n>> {extract_response(token_ids_to_text(token_ids, tokenizer), input_text)}")
    print("-" * 60)

# %% [markdown]
# Generate answers for the whole test set (110 entries, a few minutes) and keep them for evaluation.

# %%
n_eval = 10 if QUICK else len(test_data)
start = time.time()
for entry in test_data[:n_eval]:
    input_text = format_input(entry)
    token_ids = generate(model, text_to_token_ids(input_text, tokenizer).to(device), max_new_tokens=256,
                         context_size=BASE_CONFIG["context_length"], eos_id=50256)
    entry["model_response"] = extract_response(token_ids_to_text(token_ids, tokenizer), input_text)
responses_path = DATA_DIR / "instruction-data-with-response.json"
with open(responses_path, "w", encoding="utf-8") as f:
    json.dump(test_data[:n_eval], f, indent=2)
print(f"{n_eval} responses in {(time.time() - start) / 60:.1f} min -> {responses_path.name}")

# %% [markdown]
# ## 7 · Scoring the answers (book §7.8)
# The book's judge: Llama 3 8B running locally in [Ollama](https://ollama.com) (`ollama pull llama3`, then
# `ollama serve`). It gets the instruction, the correct answer and our model's answer, and returns a score 0–100.
# Book result for GPT-2 medium: **50.32** on average.

# %%
if ollama_is_running():
    scores = generate_model_scores(test_data[:n_eval], "model_response", model="llama3")
    print(f"Number of scores: {len(scores)} of {n_eval}\nAverage score: {sum(scores) / len(scores):.2f}")
else:
    print("Ollama is not running: skipping the LLM-as-judge step (install Ollama to run it).")

# %% [markdown]
# Without a judge model, a crude automatic proxy: word overlap (F1) between the model's answer and the reference.
# It rewards copying the right words and misses paraphrases, so treat it as a sanity check only.

# %%
import re

def word_f1(prediction, reference):
    p, r = re.findall(r"\w+", prediction.lower()), re.findall(r"\w+", reference.lower())
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if not p or not r or common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)

f1 = [word_f1(e["model_response"], e["output"]) for e in test_data[:n_eval]]
print(f"word-overlap F1 over {n_eval} test answers: {sum(f1) / len(f1):.2f} (0 = nothing in common, 1 = identical words)")

# %% [markdown]
# ## 8 · Where to go from here (book §7.9)
# Real assistants add **preference tuning** after instruction tuning (RLHF, or the simpler DPO: train on pairs of
# "preferred vs rejected" answers). The book's repo has DPO from scratch in `ch07/04_preference-tuning-with-dpo`.
#
# ## 🐛 Bug zoo
# - **Masking every padding token** (including the first `<|endoftext|>`): the model never learns to stop and
#   rambles until `max_new_tokens`.
# - **Changing the prompt template at inference time**: the model was trained to answer after `### Response:`;
#   a different format makes it continue the prompt instead.
# - **Padding to the whole dataset's longest example**: correct but wasteful; per-batch padding is faster.
# - **Forgetting `eos_id`** when generating: answers run on into made-up "### Instruction:" sections.
#
# ## 🏋️ Exercises
# **7.1 · Phi-3 prompt style.** Use `InstructionDataset(..., style="phi3")` and strip `<|assistant|>:` when extracting.
# <details><summary>Solution</summary>About 17% faster to train (shorter inputs) with a similar score (~50 in the book).</details>
#
# **7.2 · Mask the instruction.** Compute the loss only on the response tokens.
# <details><summary>Solution</summary>
#
# ```python
# class InstructionDatasetMasked(torch.utils.data.Dataset):
#     def __init__(self, data, tokenizer):
#         self.items = [(len(tokenizer.encode(format_input(e))), tokenizer.encode(format_input(e) + format_response(e)))
#                       for e in data]
#     def __getitem__(self, i):
#         return self.items[i]
#     def __len__(self):
#         return len(self.items)
#
# def collate_masked(batch, **kwargs):
#     lengths, items = zip(*batch)
#     inputs, targets = custom_collate_fn(list(items), **kwargs)
#     for row, n in enumerate(lengths):
#         targets[row, :n - 1] = -100      # positions that predict prompt tokens
#     return inputs, targets
# ```
# The book reports a slightly *worse* score with masking on this dataset (about 4 points with the Llama 3 judge).
# </details>
#
# **7.3 · The original Alpaca dataset** (52,002 examples): point `load_instruction_data` at
# `https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json`.
# <details><summary>Solution</summary>Same code; use <code>batch_size=4</code> and <code>allowed_max_length=512</code> to fit in memory, and expect hours on CPU.</details>
#
# **7.4 · LoRA for instruction tuning.** Freeze the model, call `replace_linear_with_lora(model, rank=16, alpha=16)`
# (appendix E), train as above.
# <details><summary>Solution</summary>In the book: ~28% faster on a GPU with a similar Llama 3 score (~50), training ~2% of the parameters; see notebook 09.</details>
#
# ## 🧠 Self-test
# <details><summary>1. What changes between pretraining and instruction fine-tuning?</summary>Only the data (formatted instruction/response examples) and the starting point (pretrained weights). The loss and the loop are the same.</details>
# <details><summary>2. Why keep one &lt;|endoftext|&gt; in the targets?</summary>So the model learns to emit it when the answer is complete, which lets generation stop.</details>
# <details><summary>3. What does ignore_index = −100 do?</summary>cross_entropy skips those positions: they contribute neither to the loss nor to the average.</details>
# <details><summary>4. Why pad per batch?</summary>Shorter tensors mean less wasted compute than padding everything to the longest example in the dataset.</details>
# <details><summary>5. How does the book evaluate the answers?</summary>A larger model (Llama 3 8B via Ollama) scores each answer 0–100 against the reference answer.</details>
#
# ## 🔗 Connect the dots
# - Chapter 5 gave the loss, the loop and the weights; chapter 2's "targets = inputs shifted by one" is still the core.
# - The same recipe, scaled up and followed by preference tuning, is how chat assistants are made.
# - Next book: *Build a Reasoning Model (From Scratch)* starts from an instruction-tuned model and teaches it to reason.
#
# ## 📚 Go deeper
# - Book repo bonus: `ch07/02_dataset-utilities` (find near-duplicates), `ch07/03_model-evaluation`,
#   `ch07/04_preference-tuning-with-dpo`, `ch07/05_dataset-generation` (make your own dataset with Llama 3), `ch07/06_user_interface`
# - Raschka, [*Evaluating LLMs: 4 approaches*](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches)
# - Taori et al. 2023, [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca): the template used here
# - Rafailov et al. 2023, [*Direct Preference Optimization*](https://arxiv.org/abs/2305.18290)
