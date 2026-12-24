# %% [markdown]
# # 02 · Working with text data (Chapter 2)
# *Study notebook for* Build a Large Language Model (From Scratch) *by Sebastian Raschka*
#
# ![roadmap](../figures/roadmap_ch02.png)
#
# | | |
# |---|---|
# | **Book** | Chapter 2, sections 2.1–2.8 |
# | **Summary** | [the chapter as one story](../docs/summaries/2-working-with-text.md), also on [the illustrated scroll](https://rouaaguesmi1.github.io/undrestanding-llms/book.html#ch-2) |
# | **Video** | Raschka's free course, video 2 "Working with text data" ([playlist](https://www.youtube.com/playlist?list=PLTKMiZHVd_2IIEsoJrWACkIxLRdfMlw11)) |
# | **Code** | `llm_from_scratch/tokenizers.py`, `llm_from_scratch/data.py` |
# | **Time** | ~60 min, runs in seconds |
#
# ## TL;DR
# 1. A network only eats numbers: **tokenize** text into pieces, map each piece to an **ID** (its row in a vocabulary).
# 2. GPT-2 uses **byte pair encoding (BPE)**: frequent words are one token, rare words split into sub-word pieces, so
#    *any* string can be encoded and no "unknown" token is needed.
# 3. Training pairs come from a **sliding window**: input = tokens `[i, i+n)`, target = the same window **shifted by one**.
# 4. An **embedding layer** is a trainable lookup table: ID → vector (768 numbers in GPT-2).
# 5. **Positional embeddings** are added so the model knows the order of tokens. Result: a `(batch, tokens, 768)` tensor.
#
# ## The idea in plain words
# Chop the text into pieces and number them like entries in a dictionary. Give every dictionary entry a
# list of 768 adjustable "traits" (its embedding), and give every seat in the sentence a list of traits too
# (its position). The model reads, for each token, *entry traits + seat traits*.
#
# ![text pipeline](../figures/ch2_text_pipeline.png)

# %%
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llm_from_scratch").is_dir())
sys.path.insert(0, str(ROOT))

import re
import tiktoken
import torch
from llm_from_scratch.data import create_dataloader_v1, load_the_verdict
from llm_from_scratch.tokenizers import SimpleTokenizerV1, SimpleTokenizerV2, TinyBPE, build_vocab, split_text

raw_text = load_the_verdict()
print(f"{len(raw_text):,} characters")
print(raw_text[:99])

# %% [markdown]
# ## 1 · Why vectors? (book §2.1)
# Words are categories, not quantities: "cat" is not "twice" anything. Mapping each word to a vector lets a
# network *learn* where it sits, so that similar words end up close (word2vec showed this in 2013).
# LLMs learn their own embeddings during training instead of using a fixed word2vec table.
#
# ## 2 · Splitting text into tokens (book §2.2)
# Start with a regular expression that splits on whitespace and punctuation but **keeps** the punctuation:

# %%
print(re.split(r'([,.:;?_!"()\']|--|\s)', "Hello, world. Is this-- a test?"))
print(split_text("Hello, world. Is this-- a test?"))   # same, with empty strings / spaces removed

tokens = split_text(raw_text)
print(len(tokens), "tokens;", tokens[:12])

# %% [markdown]
# Removing whitespace is a design choice. For Python code you would keep it (indentation matters); GPT-2's
# real tokenizer keeps spaces *inside* tokens (" effort" with a leading space).
#
# ## 3 · From tokens to IDs (book §2.3)

# %%
vocab = build_vocab(tokens)                         # sorted unique tokens + 2 special tokens
print("vocabulary size:", len(vocab))
print(list(vocab.items())[:8], "...", list(vocab.items())[-3:])

# %% [markdown]
# ## 4 · A tokenizer class, and why it breaks (book §2.3–2.4)

# %%
tokenizer = SimpleTokenizerV1(vocab)
text = '"It\'s the last he painted, you know," Mrs. Gisburn said with pardonable pride.'
ids = tokenizer.encode(text)
print(ids)
print(tokenizer.decode(ids))

try:
    tokenizer.encode("Hello, do you like tea?")
except KeyError as err:
    print("KeyError:", err, "<- 'Hello' never appears in The Verdict")

# %% [markdown]
# ### 🔮 Predict
# `SimpleTokenizerV2` maps unknown words to `<|unk|>`. What will this decode to?
# `"Hello, do you like tea? <|endoftext|> In the sunlit terraces of the palace."`

# %%
tokenizer = SimpleTokenizerV2(vocab)
text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of the palace."
print(tokenizer.encode(text))
print(tokenizer.decode(tokenizer.encode(text)))

# %% [markdown]
# Special tokens in practice:
# - `<|endoftext|>`: separates unrelated documents during training (GPT-2 also reuses it for padding).
# - `<|unk|>`: not needed by GPT-2, because BPE can always fall back to smaller pieces.
# - Others you will meet elsewhere: `[BOS]`/`[EOS]` (begin / end of sequence), `[PAD]`.
#
# ## 5 · Byte pair encoding (book §2.5)
# GPT-2's tokenizer (`tiktoken`, written in Rust, fast) has 50,257 tokens: 256 single bytes, 50,000 learned
# merges, and `<|endoftext|>`.

# %%
gpt2_tok = tiktoken.get_encoding("gpt2")
text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace."
ids = gpt2_tok.encode(text, allowed_special={"<|endoftext|>"})
print(ids)
print([gpt2_tok.decode([i]) for i in ids])

# %% [markdown]
# `someunknownPlace` became `'some', 'unknown', 'Place'`: no word is ever unknown.
#
# **How BPE learns its vocabulary:** start from single bytes; repeatedly find the most frequent pair of
# neighbouring tokens in the training text and glue it into a new token. Below: a 60-line BPE (`TinyBPE`) trained
# on *The Verdict* only.
#
# ![BPE merges](../figures/ch2_bpe_merges.gif)

# %%
bpe = TinyBPE().train(raw_text, vocab_size=256 + 30, verbose=True)

# %%
sample = "Gisburn painted his own picture"
for k in (0, 10, 30):
    small = TinyBPE()
    small.vocab, small.merges = bpe.vocab, dict(list(bpe.merges.items())[:k])
    print(f"{k:3d} merges -> {small.token_strings(small.encode(sample))}")

# %% [markdown]
# With more merges, frequent words become single tokens. GPT-2's 50,000 merges were learned on ~40 GB of web
# text, which is why common English words are one token and rare words are split.
#
# ## 6 · Sliding window: turning a text into training examples (book §2.6)
# ![sliding window](../figures/ch2_sliding_window.gif)
#
# The labels come from the text itself: the target is the input **shifted one token to the right**. One window of
# 4 tokens = 4 prediction tasks ("I" → "H", "I H" → "AD", …).

# %%
enc_text = gpt2_tok.encode(raw_text)
print("tokens in the story:", len(enc_text))
x, y = enc_text[50:54], enc_text[51:55]
for i in range(1, 5):
    print(f"{gpt2_tok.decode(x[:i])!r:32} --> {gpt2_tok.decode([y[i - 1]])!r}")

# %%
dataloader = create_dataloader_v1(raw_text, batch_size=1, max_length=4, stride=1, shuffle=False)
data_iter = iter(dataloader)
print(next(data_iter))
print(next(data_iter))

# %% [markdown]
# ### 🔮 Predict
# With `batch_size=8, max_length=4, stride=4`, what is the shape of one input batch, and does the second row
# start where the first ended?

# %%
dataloader = create_dataloader_v1(raw_text, batch_size=8, max_length=4, stride=4, shuffle=False)
inputs, targets = next(iter(dataloader))
print("inputs:\n", inputs, "\ntargets:\n", targets)

# %% [markdown]
# Shape `(8, 4)`. With `stride == max_length` consecutive windows touch but do not overlap, so each token is
# used once per epoch (less overfitting than heavy overlap).
#
# ## 7 · Token embeddings (book §2.7)
# ![embedding lookup](../figures/ch2_embedding_lookup.png)

# %%
torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(6, 3)          # vocabulary of 6, vectors of size 3
print(embedding_layer.weight)
print(embedding_layer(torch.tensor([2, 3, 5, 1])))  # rows 2, 3, 5, 1

one_hot = torch.nn.functional.one_hot(torch.tensor([2, 3, 5, 1]), num_classes=6).float()
print("same as one_hot @ W:", torch.allclose(one_hot @ embedding_layer.weight, embedding_layer(torch.tensor([2, 3, 5, 1]))))

# %% [markdown]
# ## 8 · Positional embeddings, and the final shape (book §2.8)
# Self-attention (chapter 3) has no built-in sense of order: shuffle the tokens and it computes the same thing
# for each one. So we add a learned vector per **position**. GPT-2 learns them (absolute positions);
# many newer models (Llama, Qwen…) use rotary position embeddings (RoPE) instead.

# %%
vocab_size, output_dim, max_length = 50257, 256, 4
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
pos_embedding_layer = torch.nn.Embedding(max_length, output_dim)

dataloader = create_dataloader_v1(raw_text, batch_size=8, max_length=max_length, stride=max_length, shuffle=False)
inputs, targets = next(iter(dataloader))
token_embeddings = token_embedding_layer(inputs)
pos_embeddings = pos_embedding_layer(torch.arange(max_length))
input_embeddings = token_embeddings + pos_embeddings          # broadcasting: (8,4,256) + (4,256)

for name, t in [("inputs (token IDs)", inputs), ("token_embeddings", token_embeddings),
                ("pos_embeddings", pos_embeddings), ("input_embeddings", input_embeddings)]:
    print(f"{name:20s} {tuple(t.shape)}")

# %% [markdown]
# **Shape trace for this chapter**
#
# | step | shape | meaning |
# |---|---|---|
# | raw text | 20,479 characters | |
# | token IDs (whole story) | 5,145 | GPT-2 BPE |
# | one batch of inputs | (8, 4) | 8 windows × 4 tokens |
# | token embeddings | (8, 4, 256) | each ID → 256 numbers |
# | positional embeddings | (4, 256) | one vector per position, shared by the batch |
# | input embeddings | (8, 4, 256) | what chapter 3's attention receives |
#
# ## 🐛 Bug zoo

# %%
# Bug 1: forgetting to allow the special token
try:
    gpt2_tok.encode("end of story <|endoftext|> next story")
except ValueError as err:
    print("ValueError:", str(err)[:80], "...")

# Bug 2: target = input (no shift) -> the model would learn to copy, not to predict
# Bug 3: stride > max_length silently skips tokens:
dl = create_dataloader_v1(raw_text, batch_size=1, max_length=4, stride=6, shuffle=False)
a, _ = next(iter(dl))
print("\nwindow covers", a.tolist(), "but tokens", enc_text[4:6], "are never inputs")

# Bug 4: IDs that do not exist in the embedding table
try:
    torch.nn.Embedding(6, 3)(torch.tensor([6]))
except IndexError as err:
    print("\nIndexError:", err)

# %% [markdown]
# ## 🏋️ Exercises
# **2.1 · BPE on unknown words.** Encode the made-up string `"Akwirw ier"` with the GPT-2 tokenizer, print each
# token ID's string, and decode the IDs back.
# <details><summary>Solution</summary>
#
# ```python
# ids = gpt2_tok.encode("Akwirw ier")      # [33901, 86, 343, 86, 220, 959]
# print([gpt2_tok.decode([i]) for i in ids])   # ['Ak', 'w', 'ir', 'w', ' ', 'ier']
# print(gpt2_tok.decode(ids))              # 'Akwirw ier'
# ```
# </details>
#
# **2.2 · Strides and context sizes.** Build loaders with `max_length=2, stride=2` and `max_length=8, stride=2`.
# How do the batches overlap?
# <details><summary>Solution</summary>
#
# `max_length=2, stride=2` → rows `[40, 367], [2885, 1464], …` (no overlap). `max_length=8, stride=2` → each row
# starts 2 tokens after the previous one, so rows share 6 of their 8 tokens.
# </details>

# %%
# your turn: exercise 2.1 and 2.2
print(gpt2_tok.encode("Akwirw ier"))

# %% [markdown]
# ## 🧠 Self-test
# <details><summary>1. Why does GPT-2 not need an &lt;|unk|&gt; token?</summary>BPE starts from the 256 possible bytes, so any string can be encoded by falling back to smaller pieces.</details>
# <details><summary>2. Where do the training labels come from?</summary>From the text itself: the target sequence is the input shifted by one token.</details>
# <details><summary>3. What is an embedding layer, mechanically?</summary>A trainable matrix of shape (vocabulary size, embedding dim); token ID i selects row i.</details>
# <details><summary>4. Why add positional embeddings?</summary>Attention treats tokens as an unordered set; position vectors tell the model which token came where.</details>
# <details><summary>5. Shape of the input embeddings for batch 8, context 4, dim 256?</summary>(8, 4, 256).</details>
#
# ## 🔗 Connect the dots
# - Chapter 3 receives the `(batch, tokens, dim)` tensor built here and lets tokens exchange information.
# - Chapter 4 wraps this chapter's two embedding layers into `GPTModel.tok_emb` and `GPTModel.pos_emb`.
# - Chapter 5 trains with `create_dataloader_v1(..., max_length=256, stride=256)`, exactly this loader.
#
# ## 📚 Go deeper
# - Sebastian Raschka, [*Implementing A Byte Pair Encoding (BPE) Tokenizer From Scratch*](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html)
# - Andrej Karpathy, *Let's build the GPT Tokenizer* (video, linked from [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero)) and [minbpe](https://github.com/karpathy/minbpe)
# - Book repo bonus material: `ch02/05_bpe-from-scratch`, `ch02/03_bonus_embedding-vs-matmul`, `ch02/04_bonus_dataloader-intuition` in [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)
# - [tiktokenizer](https://tiktokenizer.vercel.app/): type text, see the tokens of many real tokenizers
