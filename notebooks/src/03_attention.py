# %% [markdown]
# # 03 · Coding attention mechanisms (Chapter 3)
# *Study notebook for* Build a Large Language Model (From Scratch) *by Sebastian Raschka*
#
# ![roadmap](../figures/roadmap_ch03.png)
#
# | | |
# |---|---|
# | **Book** | Chapter 3, sections 3.1–3.6 |
# | **Summary** | [the chapter as one story](../docs/summaries/3-attention.md), also on [the illustrated scroll](https://rouaaguesmi1.github.io/undrestanding-llms/book.html#ch-3) |
# | **Video** | Raschka's free course, video 3 "Coding attention mechanisms" (2 h 15 min, [playlist](https://www.youtube.com/playlist?list=PLTKMiZHVd_2IIEsoJrWACkIxLRdfMlw11)) |
# | **Code** | `llm_from_scratch/attention.py` |
# | **Time** | ~90 min: the most important chapter of the book, go slowly |
#
# ## TL;DR
# 1. **Self-attention** replaces each token's vector by a **weighted average of all token vectors**, with weights
#    computed from how well tokens "match" (dot products → softmax).
# 2. Trainable **query, key, value** projections let the model learn *what* to match on and *what* to pass along.
# 3. Scores are divided by **√d_k** so softmax does not saturate.
# 4. A **causal mask** hides future tokens (a GPT must predict them, so it may not see them).
# 5. **Multi-head** attention runs several attentions in parallel on slices of the vectors, then mixes them.
#
# ## The idea in plain words
# In "The cat sat on the mat because **it** was tired", to understand *it* you must look back at *cat*.
# Attention lets *it* ask every earlier word "are you what I refer to?" (its **query**). Every word holds up a
# label describing itself (its **key**). Good matches get high weights, and *it* absorbs those words' content
# (their **values**). Every word does this at the same time, in parallel.
#
# ## Four steps, four versions
# | version | adds | book |
# |---|---|---|
# | `simple_attention` | dot-product similarity, no weights | §3.3 |
# | `SelfAttention_v1/v2` | trainable W_q, W_k, W_v + scaling | §3.4 |
# | `CausalAttention` | mask + dropout, batches | §3.5 |
# | `MultiHeadAttention` | many heads in parallel | §3.6 |

# %%
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llm_from_scratch").is_dir())
sys.path.insert(0, str(ROOT))

import inspect
import torch
from llm_from_scratch.attention import (EXAMPLE_INPUTS, EXAMPLE_WORDS, CausalAttention, MultiHeadAttention,
                                        MultiHeadAttentionWrapper, SelfAttention_v1, SelfAttention_v2, causal_mask)

inputs = EXAMPLE_INPUTS       # 6 tokens, 3-dim embeddings: "Your journey starts with one step"
print(inputs)

# %% [markdown]
# ## 1 · Why attention? (book §3.1–3.2)
# Before transformers, translation used recurrent networks (RNNs): the encoder squeezed the *entire* input sentence
# into one hidden vector, and the decoder had to work from that bottleneck. Long sentences lost information.
# **Attention** (Bahdanau et al., 2014) let the decoder look back at *every* input position; the transformer (2017)
# kept only the attention and dropped the recurrence.
#
# ## 2 · Attention without trainable weights (book §3.3)
# Take "journey" (token 2) as the **query**. Score it against every token with a dot product, normalize with
# softmax, and average all tokens with those weights.

# %%
query = inputs[1]
attn_scores_2 = torch.tensor([torch.dot(x_i, query) for x_i in inputs])
attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
context_vec_2 = attn_weights_2 @ inputs
print("scores :", attn_scores_2)
print("weights:", attn_weights_2, "sum =", attn_weights_2.sum().item())
print("context vector for 'journey':", context_vec_2)

# %% [markdown]
# Now for **all** tokens at once: one matrix product computes every pairwise dot product.

# %%
attn_scores = inputs @ inputs.T          # (6, 6)
attn_weights = torch.softmax(attn_scores, dim=-1)
all_context_vecs = attn_weights @ inputs
print(attn_weights)
print("row 2 of the full version == the single-query version:", torch.allclose(all_context_vecs[1], context_vec_2))

# %% [markdown]
# ![attention heatmaps](../figures/ch3_attention_heatmaps.png)
#
# ## 3 · Trainable weights: query, key, value (book §3.4)
# The embeddings themselves are not ideal for matching. Three learned matrices project each token into
# - a **query** q (what am I looking for?),
# - a **key** k (what do I contain?),
# - a **value** v (what do I pass on if selected?).
#
# ![qkv recipe](../figures/ch3_qkv_recipe.png)

# %%
torch.manual_seed(123)
d_in, d_out = 3, 2
W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

query_2 = inputs[1] @ W_query
keys, values = inputs @ W_key, inputs @ W_value
attn_scores_2 = query_2 @ keys.T
attn_weights_2 = torch.softmax(attn_scores_2 / keys.shape[-1] ** 0.5, dim=-1)
context_vec_2 = attn_weights_2 @ values
print("query_2:", query_2)
print("scores :", attn_scores_2)
print("weights:", attn_weights_2)
print("context:", context_vec_2)

# %% [markdown]
# ### Why divide by √d_k? A 10-second experiment
# Dot products of random vectors grow with the dimension. Large scores make softmax nearly one-hot, and a
# one-hot softmax has almost zero gradient (learning stalls).

# %%
torch.manual_seed(0)
for d in (2, 64, 768):
    q, K = torch.randn(1000, 1, d), torch.randn(1000, 6, d)     # 1,000 random trials, 6 keys each
    s = (q @ K.transpose(1, 2)).squeeze(1)                      # (1000, 6) scores
    raw = torch.softmax(s, dim=-1).max(dim=-1).values.mean()
    scaled = torch.softmax(s / d ** 0.5, dim=-1).max(dim=-1).values.mean()
    print(f"d={d:4d}  score std {s.std():5.1f} | average largest weight: unscaled {raw:.2f}, scaled {scaled:.2f}")

# %% [markdown]
# The same computation as a reusable module. `v2` uses `nn.Linear` (better initialization than `torch.rand`).

# %%
print(inspect.getsource(SelfAttention_v2))
torch.manual_seed(123)
print("v1:", SelfAttention_v1(d_in, d_out)(inputs)[:2])
torch.manual_seed(789)
print("v2:", SelfAttention_v2(d_in, d_out)(inputs)[:2])

# %% [markdown]
# ## 4 · Causal attention: no peeking at the future (book §3.5)
# ![causal mask](../figures/ch3_causal_mask.gif)
#
# During training the model sees a whole sequence at once, but each position must predict the *next* token, so it
# must not see tokens to its right. Mask the scores above the diagonal with `-inf` **before** softmax.

# %%
torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in, d_out)
queries, keys = sa_v2.W_query(inputs), sa_v2.W_key(inputs)
attn_scores = queries @ keys.T

mask = causal_mask(6)
masked = attn_scores.masked_fill(mask, -torch.inf)
attn_weights = torch.softmax(masked / keys.shape[-1] ** 0.5, dim=-1)
print(attn_weights)

# The alternative from the book: softmax first, zero the future, renormalize. Same result:
w = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1) * (~mask)
print("same weights:", torch.allclose(w / w.sum(dim=-1, keepdim=True), attn_weights))

# %% [markdown]
# **Dropout on attention weights** randomly drops some of the attention links during training (and scales the rest
# by 1/(1−p) so the expected sum is unchanged). It is only active in `model.train()` mode.

# %%
torch.manual_seed(123)
print(torch.nn.Dropout(0.5)(torch.ones(6, 6)))

# %% [markdown]
# `CausalAttention` packages mask + dropout and handles a **batch** (note `keys.transpose(1, 2)` instead of `.T`):

# %%
batch = torch.stack((inputs, inputs), dim=0)       # (2, 6, 3): 2 sequences of 6 tokens
torch.manual_seed(123)
ca = CausalAttention(d_in, d_out, context_length=6, dropout=0.0)
print("output shape:", ca(batch).shape)

# Proof of causality: changing the LAST token must not change the outputs of earlier tokens
changed = batch.clone()
changed[:, -1] = torch.tensor([9.0, 9.0, 9.0])
print("earlier outputs unchanged:", torch.allclose(ca(batch)[:, :-1], ca(changed)[:, :-1]))

# %% [markdown]
# ## 5 · Multi-head attention (book §3.6)
# One head = one way of deciding "who matters". Several heads in parallel can track different relations (syntax,
# references, position…). Simplest version: stack several `CausalAttention` modules and concatenate.

# %%
torch.manual_seed(123)
mha_wrapper = MultiHeadAttentionWrapper(d_in, d_out, 6, 0.0, num_heads=2)
print(mha_wrapper(batch).shape, "<- 2 heads x 2 dims concatenated")

# %% [markdown]
# The efficient version used in GPT does **one** big projection and splits it into heads with `view` + `transpose`:
#
# ![multi-head split](../figures/ch3_multihead_split.png)

# %%
print(inspect.getsource(MultiHeadAttention.forward))

# %% [markdown]
# ### 🔮 Predict the shapes
# For `MultiHeadAttention(d_in=768, d_out=768, context_length=1024, dropout=0.0, num_heads=12)` and an input of
# shape `(2, 5, 768)`: what are the shapes of `queries` after `.view`, after `.transpose(1, 2)`, of `attn_scores`,
# and of the output? Write them down, then run the trace.

# %%
mha = MultiHeadAttention(768, 768, 1024, 0.0, num_heads=12)
x = torch.rand(2, 5, 768)
b, n, _ = x.shape
q = mha.W_query(x)
print("queries               ", tuple(q.shape))
q = q.view(b, n, 12, 64)
print("after view            ", tuple(q.shape))
q = q.transpose(1, 2)
print("after transpose(1, 2) ", tuple(q.shape))
print("attn_scores           ", tuple((q @ q.transpose(2, 3)).shape))
print("output                ", tuple(mha(x).shape))
print("parameters:", f"{sum(p.numel() for p in mha.parameters()):,}")

# %% [markdown]
# `(2, 5, 768)` in, `(2, 5, 768)` out: attention never changes the shape, it changes the *content*: each token's
# vector now carries information from the tokens before it.
#
# ### Check against PyTorch's built-in (FlashAttention-style) kernel
# Modern code calls `torch.nn.functional.scaled_dot_product_attention`, which fuses the same math into one fast kernel.

# %%
import torch.nn.functional as F

split = lambda t: t.view(b, n, 12, 64).transpose(1, 2)
mha.eval()
q, k, v = split(mha.W_query(x)), split(mha.W_key(x)), split(mha.W_value(x))
ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
fused = mha.out_proj(ctx.transpose(1, 2).reshape(b, n, 768))
print("our MultiHeadAttention == fused kernel:", torch.allclose(mha(x), fused, atol=1e-6))

# %% [markdown]
# ## 🐛 Bug zoo

# %%
scores = torch.randn(4, 4)

# Bug 1: softmax over the wrong dimension -> COLUMNS sum to 1 instead of rows
print("dim=0 row sums:", torch.softmax(scores, dim=0).sum(dim=-1))

# Bug 2: masking with 0 instead of -inf: exp(0) = 1, so the "hidden" future still gets weight
bad = torch.softmax(scores.masked_fill(causal_mask(4), 0.0), dim=-1)
print("weight on future tokens with 0-mask:", bad[0, 1:].sum().item(), "(should be 0)")

# Bug 3: .view() after .transpose() without .contiguous()
t = torch.rand(2, 12, 5, 64).transpose(1, 2)
try:
    t.view(2, 5, 768)
except RuntimeError as err:
    print("view error:", str(err)[:60], "... -> use .contiguous().view() or .reshape()")

# Bug 4: forgetting the mask entirely: the model "cheats" in training by reading the answer,
# then fails at generation time, when the future does not exist yet.

# %% [markdown]
# ## 🏋️ Exercises
# **3.1 · Make v1 and v2 agree.** Copy the weights of a `SelfAttention_v2` into a `SelfAttention_v1` so both give
# the same output. Hint: `nn.Linear` stores its weight transposed.
# <details><summary>Solution</summary>
#
# ```python
# sa_v1.W_query = torch.nn.Parameter(sa_v2.W_query.weight.T)
# sa_v1.W_key = torch.nn.Parameter(sa_v2.W_key.weight.T)
# sa_v1.W_value = torch.nn.Parameter(sa_v2.W_value.weight.T)
# ```
# </details>
#
# **3.2 · 2-dimensional output from 2 heads.** Change one argument of `MultiHeadAttentionWrapper(..., num_heads=2)`
# so that the output has 2 dimensions instead of 4.
# <details><summary>Solution</summary>Set <code>d_out=1</code>: each head outputs 1 dimension, 2 heads concatenated → 2.</details>
#
# **3.3 · GPT-2-sized attention.** Create the attention module of GPT-2 small: 12 heads, 768 in/out, context 1024.
# <details><summary>Solution</summary><code>MultiHeadAttention(768, 768, 1024, 0.0, num_heads=12)</code>: 2,360,064 parameters (the cell above).</details>

# %%
# your turn: exercise 3.1
torch.manual_seed(789)
sa_v2 = SelfAttention_v2(3, 2)
sa_v1 = SelfAttention_v1(3, 2)
# ... copy the weights here, then check:
# print(torch.allclose(sa_v1(inputs), sa_v2(inputs)))

# %% [markdown]
# ## 🧠 Self-test
# <details><summary>1. In one sentence, what does self-attention output for a token?</summary>A weighted average of the value vectors of the tokens it may see, weighted by softmax(query·key / √d_k).</details>
# <details><summary>2. Why separate keys and values?</summary>What makes a token relevant (key) and what it contributes once selected (value) are different jobs; separate projections let each be learned.</details>
# <details><summary>3. Why mask with −∞ before softmax rather than 0?</summary>exp(−∞) = 0, so masked positions get exactly zero weight and the rest still sum to 1; a 0 score would still get weight exp(0) = 1.</details>
# <details><summary>4. Shape of the attention scores in GPT-2 small for a batch of 8 sequences of 1,024 tokens?</summary>(8, 12, 1024, 1024): one 1024×1024 matrix per head per sequence.</details>
# <details><summary>5. What does out_proj do?</summary>A final 768×768 linear layer that mixes the concatenated outputs of all heads.</details>
# <details><summary>6. Cost of attention vs sequence length?</summary>Quadratic: the score matrix is n×n, the main reason context windows are expensive.</details>
#
# ## 🔗 Connect the dots
# - Input: the `(batch, tokens, emb_dim)` embeddings from chapter 2. Output: same shape, but context-aware.
# - Chapter 4 puts `MultiHeadAttention` inside `TransformerBlock`, with `d_in = d_out = 768`, 12 heads.
# - Chapter 6 relies on the causal mask: only the **last** token has seen the whole message.
#
# ## 📚 Go deeper
# - Sebastian Raschka, [*Understanding and Coding Self-Attention, Multi-Head Attention, Causal-Attention, and Cross-Attention in LLMs*](https://sebastianraschka.com/blog/2023/self-attention-from-scratch.html)
# - 3Blue1Brown, [*Attention in transformers, visually explained*](https://3blue1brown.substack.com/p/visualizing-attention) (video + text)
# - [Transformer Explainer](https://poloclub.github.io/transformer-explainer/): run GPT-2 in your browser and watch the attention
# - Jay Alammar, [*The Illustrated GPT-2*](https://jalammar.github.io/illustrated-gpt2/)
# - Book repo bonus: `ch03/02_bonus_efficient-multihead-attention` (benchmarks of 10 implementations) and `ch03/03_understanding-buffers`
# - Variants used by newer models (grouped-query, multi-head latent, sliding window): Raschka's [*visual attention variants*](https://magazine.sebastianraschka.com/p/visual-attention-variants) and repo folders `ch04/04_gqa`, `ch04/05_mla`, `ch04/06_swa`
