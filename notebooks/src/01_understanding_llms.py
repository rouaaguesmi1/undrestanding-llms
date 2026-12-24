# %% [markdown]
# # 01 · Understanding large language models (Chapter 1)
# *Study notebook for* Build a Large Language Model (From Scratch) *by Sebastian Raschka*
#
# ![roadmap](../figures/roadmap.png)
#
# | | |
# |---|---|
# | **Book** | Chapter 1, sections 1.1–1.7 (no code in the book; this notebook adds a hands-on mini project) |
# | **Summary** | [the chapter as one story](../docs/summaries/1-understanding-llms.md), also on [the illustrated scroll](https://rouaaguesmi1.github.io/undrestanding-llms/book.html#ch-1) |
# | **Time** | ~30 min |
# | **Key idea** | An LLM is a next-token predictor trained on a huge amount of text, then fine-tuned |
#
# ## TL;DR
# 1. An **LLM** is a deep neural network trained to **predict the next token** of text. That single skill, learned on
#    hundreds of billions of tokens, produces translation, summarizing, coding… without training for them separately.
# 2. Modern LLMs use the **transformer** architecture, whose core is **self-attention**: every token decides which
#    earlier tokens matter for it.
# 3. **GPT** models keep only the transformer's **decoder** half and generate text left to right, one token at a time.
# 4. Training happens in two stages: **pretraining** on raw text (labels come for free: the next word) → a
#    *foundation model*; then **fine-tuning** on smaller labeled data → a classifier or an assistant.
# 5. This book builds all of it at a size a laptop can handle: GPT-2 small, 124M parameters.
#
# ## The idea in plain words
# Your phone's keyboard suggests the next word. An LLM is the same idea scaled up enormously: it has read a large
# share of the internet and has billions of adjustable knobs (parameters). To guess the next word *well* in any
# context, it has to soak up grammar, facts, and some reasoning patterns, because they all help the prediction.
#
# ## You will be able to…
# - [ ] place LLMs inside AI → machine learning → deep learning
# - [ ] explain pretraining vs fine-tuning, and why pretraining needs no human labels
# - [ ] explain the difference between encoder (BERT) and decoder (GPT) models
# - [ ] build and evaluate the world's smallest language model (section 5)

# %%
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llm_from_scratch").is_dir())
sys.path.insert(0, str(ROOT))

import math
import torch

# %% [markdown]
# ## 1 · Where LLMs sit
# ![AI hierarchy](../figures/ch1_ai_hierarchy.png)
#
# - **Machine learning**: the computer learns rules from examples instead of a programmer writing them.
#   Classic example: a spam filter learned from emails labeled spam / not spam.
# - **Deep learning**: machine learning with neural networks of many layers, which learn their own
#   features (no hand-crafted "count the exclamation marks").
# - **LLMs**: deep networks for text, trained at very large scale. "Large" refers to both the parameter count
#   (millions → trillions) and the data (billions → trillions of tokens).
#
# ## 2 · The transformer and its two halves
# ![transformer family](../figures/ch1_transformer_family.png)
#
# The original transformer (*Attention Is All You Need*, 2017) translated text with two parts:
# an **encoder** that reads the whole input and a **decoder** that writes the output one token at a time.
#
# | | Encoder-style (BERT) | Decoder-style (GPT) |
# |---|---|---|
# | Training task | fill in masked words | predict the next word |
# | Sees | the whole sentence, both directions | only the tokens to the left |
# | Good at | classification, search, embeddings | generating text, following instructions |
#
# Not every LLM is a transformer (recurrent and state-space models such as Mamba exist), and not every
# transformer is an LLM (vision transformers exist). In practice the two terms are often used interchangeably.
#
# ## 3 · Data: how much text?
# ![GPT-3 data](../figures/ch1_gpt3_data.png)
#
# GPT-3 (175B parameters) was trained on 300B tokens sampled from ~500B available. Estimated cost of that run:
# several million dollars of cloud compute. This is why the book *also* shows how to load OpenAI's free GPT-2
# weights (chapter 5) instead of only training from scratch.
#
# ## 4 · Two stages of training
# | Stage | Data | Labels | Result |
# |---|---|---|---|
# | Pretraining | raw text, huge | none needed: the next word *is* the label ("self-supervised") | foundation / base model: completes text |
# | Fine-tuning: classification | e.g. SMS + spam / not spam | class labels | a classifier (chapter 6) |
# | Fine-tuning: instructions | instruction → answer pairs | the answers | an assistant (chapter 7) |
#
# **Emergent behavior**: GPT models translate surprisingly well although nobody trained them on translation:
# translation examples sit inside the web text, and predicting them well requires the skill.
#
# ## 5 · Mini project: the world's smallest language model
# A language model assigns a probability to the next symbol. The simplest possible one looks **only at the
# previous character** and counts. Let's build it on the short story used throughout the book
# (*The Verdict*, Edith Wharton, 1908, public domain).

# %%
from llm_from_scratch.data import load_the_verdict

text = load_the_verdict()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
print(f"{len(text):,} characters, {len(chars)} distinct")

counts = torch.zeros(len(chars), len(chars))
for current, following in zip(text, text[1:]):
    counts[stoi[current], stoi[following]] += 1
probs = (counts + 0.1) / (counts + 0.1).sum(dim=1, keepdim=True)   # +0.1: never assign probability 0

for c in ["t", "h", "."]:
    top = torch.topk(probs[stoi[c]], 3)
    print(f"after {c!r}:", ", ".join(f"{chars[i]!r} {p:.0%}" for p, i in zip(top.values, top.indices)))

# %% [markdown]
# ### 🔮 Predict: what will text sampled from this model look like?
# Words? Gibberish? Something in between? Decide, then run.

# %%
generator = torch.Generator().manual_seed(123)
c, out = "T", ["T"]
for _ in range(250):
    c = chars[torch.multinomial(probs[stoi[c]], 1, generator=generator).item()]
    out.append(c)
print("".join(out))

# %% [markdown]
# Word-shaped gibberish: right letter frequencies, plausible pairs, no meaning. One character of context is far too little.
#
# ### How good is it? Cross-entropy and perplexity
# The standard score for a language model: the average of `-log(probability given to the true next symbol)`.
# Lower is better. `exp(loss)` = **perplexity**: "the model is as unsure as if it chose uniformly among this many options".

# %%
idx = torch.tensor([stoi[c] for c in text])
loss = -torch.log(probs[idx[:-1], idx[1:]]).mean()
print(f"bigram model : loss {loss:.3f}  perplexity {loss.exp():5.1f}")
print(f"uniform guess: loss {math.log(len(chars)):.3f}  perplexity {len(chars):5.1f}")

# %% [markdown]
# Knowing one previous character already cuts the uncertainty from ~60 equally likely options to about a dozen. A GPT keeps the same
# objective but changes three things:
#
# | | this bigram model | GPT-2 small (chapters 2–5) |
# |---|---|---|
# | unit | 1 character | 1 BPE token (≈ ¾ of a word) |
# | context | 1 symbol | up to 1,024 tokens |
# | "model" | a count table | 124M trained parameters, 12 transformer blocks |
# | loss on The Verdict | per character | ≈3.6 per token for OpenAI's GPT-2 (chapter 5, exercise 5.5) |
#
# Everything in the rest of the book exists to make the prediction better: better units (chapter 2), the ability
# to use long context (chapter 3), a deep network (chapter 4), and a way to train it (chapter 5).
#
# ## 6 · Peek ahead: how a GPT sees text

# %%
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")
ids = tokenizer.encode("Every effort moves you")
print(ids)
print([tokenizer.decode([i]) for i in ids])

# %% [markdown]
# Four tokens, four integers. Chapter 2 explains where these numbers come from; chapter 4 builds the model that
# turns them into a prediction for the fifth token.
#
# ## 🧠 Self-test
# <details><summary>1. Why can pretraining use text that nobody labeled?</summary>
# The label for each position is simply the next token of the same text: the data labels itself (self-supervised learning).</details>
# <details><summary>2. What is a foundation (base) model?</summary>
# The result of pretraining: a model that continues text well and can be adapted (fine-tuned) to many tasks.</details>
# <details><summary>3. Encoder vs decoder in one sentence each?</summary>
# The encoder reads all tokens at once (both directions) to build representations; the decoder generates left to right, seeing only past tokens.</details>
# <details><summary>4. Name the two kinds of fine-tuning in this book.</summary>
# Classification fine-tuning (spam detection, chapter 6) and instruction fine-tuning (a small assistant, chapter 7).</details>
# <details><summary>5. What does a perplexity of 10 mean?</summary>
# On average the model is as uncertain as a uniform choice among 10 options.</details>
#
# ## 🔗 Connect the dots
# The rest of the book follows the roadmap at the top: **build** (chapters 2–4) → **pretrain** (chapter 5) →
# **fine-tune** (chapters 6–7). Keep the bigram model in mind: chapter 5's training loss is the same
# cross-entropy you computed above.
#
# ## 📚 Go deeper
# - 3Blue1Brown, [*But what is a GPT? Visual intro to transformers*](https://www.youtube.com/watch?v=wjZofJX0v4M) (27 min): the best visual overview
# - Vaswani et al. 2017, [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762): the original transformer
# - Radford et al. 2019, [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf): GPT-2, the model this book rebuilds
# - Brown et al. 2020, [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165): GPT-3
# - Ouyang et al. 2022, [*Training language models to follow instructions*](https://arxiv.org/abs/2203.02155): InstructGPT, the step that made ChatGPT
# - Andrej Karpathy's [makemore](https://github.com/karpathy/makemore): the bigram model above, grown step by step into a transformer
