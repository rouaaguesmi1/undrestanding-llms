# %% [markdown]
# # 04 · Implementing a GPT model from scratch (Chapter 4)
# *Study notebook for* Build a Large Language Model (From Scratch) *by Sebastian Raschka*
#
# ![roadmap](../figures/roadmap_ch04.png)
#
# | | |
# |---|---|
# | **Book** | Chapter 4, sections 4.1–4.7 |
# | **Summary** | [the chapter as one story](../docs/summaries/4-gpt-model.md), also on [the illustrated scroll](https://rouaaguesmi1.github.io/undrestanding-llms/book.html#ch-4) |
# | **Video** | Raschka's free course, video 4 "Coding the LLM architecture" ([playlist](https://www.youtube.com/playlist?list=PLTKMiZHVd_2IIEsoJrWACkIxLRdfMlw11)) |
# | **Code** | `llm_from_scratch/model.py`, `llm_from_scratch/generation.py` |
# | **Time** | ~75 min, runs in under a minute |
#
# ## TL;DR
# 1. A GPT = **embeddings → N transformer blocks → final LayerNorm → linear output head**.
# 2. A **transformer block** = LayerNorm → multi-head attention → add shortcut; LayerNorm → feed-forward → add shortcut.
# 3. **LayerNorm** keeps activations in a stable range; **GELU** is a smooth ReLU; **shortcut connections** keep
#    gradients alive through deep stacks.
# 4. GPT-2 small = 12 blocks, 12 heads, 768 dims → **163M parameters** (124M if the output head reuses the token embedding).
# 5. Generation: feed the tokens, take the **last** position's logits, pick a token, append, repeat.
#
# ## The idea in plain words
# Each transformer block is one round of "meet and think": in the **attention** half tokens exchange information;
# in the **feed-forward** half every token processes what it heard, on its own. Twelve rounds later, the vector at
# the last position holds enough context to score every possible next token.
#
# ![GPT architecture](../figures/gpt_architecture.png)

# %%
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llm_from_scratch").is_dir())
sys.path.insert(0, str(ROOT))

import tiktoken
import torch
import torch.nn as nn
from llm_from_scratch.generation import generate_text_simple
from llm_from_scratch.model import (GELU, GPT_CONFIG_124M, GPT2_SIZES, ExampleDeepNeuralNetwork, FeedForward, GPTModel,
                                    LayerNorm, TransformerBlock, count_parameters, gradient_means, model_memory_mb,
                                    param_breakdown)

print(GPT_CONFIG_124M)
tokenizer = tiktoken.get_encoding("gpt2")
batch = torch.stack([torch.tensor(tokenizer.encode(t)) for t in ["Every effort moves you", "Every day holds a"]])
print(batch)

# %% [markdown]
# ## 1 · The skeleton first (book §4.1)
# Top-down design: write the outer model with placeholder parts, check the shapes, then fill in each part.

# %%
class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

    def forward(self, x):        # placeholder: does nothing yet
        return x


class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[DummyTransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = nn.Identity()
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        _, seq_len = in_idx.shape
        x = self.tok_emb(in_idx) + self.pos_emb(torch.arange(seq_len))
        x = self.trf_blocks(self.drop_emb(x))
        return self.out_head(self.final_norm(x))

torch.manual_seed(123)
logits = DummyGPTModel(GPT_CONFIG_124M)(batch)
print("logits shape:", logits.shape, "= (batch, tokens, vocabulary)")

# %% [markdown]
# Every position gets 50,257 scores: one per vocabulary token, for "what comes next after this position".
#
# ## 2 · Layer normalization (book §4.2)
# ![LayerNorm](../figures/ch4_layernorm.png)

# %%
torch.manual_seed(123)
batch_example = torch.randn(2, 5)
out = nn.Sequential(nn.Linear(5, 6), nn.ReLU())(batch_example)
print("before: mean", out.mean(dim=-1, keepdim=True).flatten(), "var", out.var(dim=-1, keepdim=True).flatten())

ln = LayerNorm(emb_dim=5)
out_ln = ln(batch_example)
torch.set_printoptions(sci_mode=False)
print("after : mean", out_ln.mean(dim=-1).detach(), "var", out_ln.var(dim=-1, unbiased=False).detach())

# %% [markdown]
# Normalization happens **per token** over its 768 features (`dim=-1`), not across the batch (that would be
# BatchNorm). So it works the same for any batch size, including 1 at generation time. `scale` and `shift` are
# learned: the model can undo the normalization where that helps.
#
# ## 3 · GELU and the feed-forward network (book §4.3)
# ![GELU vs ReLU](../figures/ch4_gelu_relu.png)

# %%
ffn = FeedForward(GPT_CONFIG_124M)
x = torch.rand(2, 3, 768)
print("in", tuple(x.shape), "-> hidden", (2, 3, 4 * 768), "-> out", tuple(ffn(x).shape))
print(f"feed-forward parameters: {count_parameters(ffn):,}")

# %% [markdown]
# The feed-forward network works on each token **separately** (no mixing between positions). It expands to 4×
# the width (3,072), applies GELU, and projects back: room to compute richer features, then compress again.
#
# ## 4 · Shortcut (residual) connections (book §4.4)
# ![shortcut gradients](../figures/ch4_shortcut_gradients.png)

# %%
layer_sizes, sample_input = [3, 3, 3, 3, 3, 1], torch.tensor([[1.0, 0.0, -1.0]])
for use_shortcut in (False, True):
    torch.manual_seed(123)
    model = ExampleDeepNeuralNetwork(layer_sizes, use_shortcut=use_shortcut)
    print(f"use_shortcut={use_shortcut}")
    for name, g in gradient_means(model, sample_input).items():
        print(f"   {name} has gradient mean of {g:.10f}")

# %% [markdown]
# Without shortcuts the gradient shrinks layer by layer on its way back (the **vanishing gradient** problem).
# With `x + layer(x)` the gradient has a direct path backwards (the derivative of `x` with respect to `x` is 1).
#
# ## 5 · The transformer block (book §4.5)

# %%
torch.manual_seed(123)
block = TransformerBlock(GPT_CONFIG_124M)
x = torch.rand(2, 4, 768)
print("input", tuple(x.shape), "-> output", tuple(block(x).shape))
print(block)

# %% [markdown]
# Shape in = shape out, which is what makes stacking 12 (or 96) blocks trivial.
#
# ## 6 · The full GPT model (book §4.6)

# %%
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
out = model(batch)
print("input batch:", tuple(batch.shape), "-> logits:", tuple(out.shape))
total = count_parameters(model)
print(f"total parameters: {total:,}")
print(f"token embedding {tuple(model.tok_emb.weight.shape)}, output head {tuple(model.out_head.weight.shape)}")
print(f"with weight tying: {total - model.out_head.weight.numel():,}")
print(f"memory in float32: {model_memory_mb(model):.2f} MB")

# %% [markdown]
# ### 🔮 Predict, then check: where do 163 million parameters live?
# Guess the biggest component before looking at the chart.
#
# ![parameter breakdown](../figures/ch4_param_breakdown.png)

# %%
for part, n in param_breakdown(GPT_CONFIG_124M).items():
    print(f"{part:24s} {n:>13,}")

# %% [markdown]
# **Weight tying**: GPT-2 used the same 50,257 × 768 matrix for the token embedding and the output head. The book
# keeps them separate because training works better that way; when we load OpenAI's weights (chapter 5) we copy
# the embedding into the output head, which gives the same model.
#
# ### Shape trace (forward hooks print what flows through each module)

# %%
rows = []
hooks = [m.register_forward_hook(lambda mod, inp, out, name=name: rows.append((name, tuple(inp[0].shape), tuple(out.shape))))
         for name, m in model.named_modules()
         if name in {"tok_emb", "pos_emb", "drop_emb", "trf_blocks.0", "trf_blocks.0.norm1", "trf_blocks.0.att",
                     "trf_blocks.0.ff", "trf_blocks.0.ff.layers.0", "trf_blocks", "final_norm", "out_head"}]
with torch.no_grad():
    model(batch)
for h in hooks:
    h.remove()
print(f"{'module':26s} {'input':18s} output")
for name, i, o in rows:
    print(f"{name:26s} {str(i):18s} {o}")

# %% [markdown]
# ## 7 · Generating text (book §4.7)
# The model outputs scores for the next token at every position; for generation we only need the **last** one.

# %%
start_context = "Hello, I am"
encoded = torch.tensor(tokenizer.encode(start_context)).unsqueeze(0)
print("encoded:", encoded)
model.eval()                          # disable dropout
out = generate_text_simple(model, encoded, max_new_tokens=6, context_size=GPT_CONFIG_124M["context_length"])
print("output ids:", out)
print("output text:", tokenizer.decode(out.squeeze(0).tolist()))

# %% [markdown]
# Gibberish, as it should be: the weights are random. Chapter 5 trains them. For a preview, here is the same loop
# with OpenAI's trained GPT-2 weights (loaded in chapter 5):
#
# ![generation with GPT-2](../figures/ch4_generation.gif)
#
# ## 🐛 Bug zoo

# %%
# Bug 1: LayerNorm without keepdim -> broadcasting error (or silent nonsense for square shapes)
x = torch.rand(2, 5)
try:
    (x - x.mean(dim=-1)) / x.std(dim=-1)
except RuntimeError as err:
    print("keepdim bug:", str(err)[:75])

# Bug 2: forgetting model.eval(): dropout changes the output every call
model.train()
with torch.no_grad():
    print("train mode, same input -> same logits?", torch.equal(model(batch), model(batch)))
model.eval()
with torch.no_grad():
    print("eval mode,  same input -> same logits?", torch.equal(model(batch), model(batch)))

# Bug 3: sequences longer than context_length -> position index out of range
small = GPTModel({**GPT_CONFIG_124M, "context_length": 4, "n_layers": 1})
try:
    small(torch.zeros(1, 6, dtype=torch.long))
except IndexError as err:
    print("too long:", str(err)[:60], "-> crop with idx[:, -context_size:]")

# %% [markdown]
# ## 🏋️ Exercises
# **4.1 · Feed-forward vs attention.** Count the parameters of `block.ff` and `block.att`. Which is bigger?
# <details><summary>Solution</summary>Feed-forward 4,722,432; attention 2,360,064: the feed-forward half holds about twice as many parameters.</details>
#
# **4.2 · Bigger GPTs.** Compute parameters and memory of GPT-2 medium, large and XL (only `emb_dim`, `n_layers`,
# `n_heads` change). You don't need to instantiate them: use `param_breakdown`.
# <details><summary>Solution</summary>XL: 1,637,792,000 parameters, 1,557,380,800 with weight tying, 6,247.68 MB in float32 (cell below).</details>
#
# **4.3 · Separate dropout rates.** Use three config keys `drop_rate_emb`, `drop_rate_attn`, `drop_rate_shortcut`
# instead of one `drop_rate`.
# <details><summary>Solution</summary>
#
# Pass `cfg["drop_rate_attn"]` to `MultiHeadAttention(dropout=...)`, use `cfg["drop_rate_shortcut"]` for
# `TransformerBlock.drop_shortcut`, and `cfg["drop_rate_emb"]` for `GPTModel.drop_emb`. Nothing else changes.
# </details>

# %%
block = TransformerBlock(GPT_CONFIG_124M)
print(f"4.1  feed-forward {count_parameters(block.ff):,} | attention {count_parameters(block.att):,}")
for name, size in GPT2_SIZES.items():
    p = param_breakdown({**GPT_CONFIG_124M, **size})
    print(f"4.2  {name:20s} total {p['total']:>14,} | tied {p['total_weight_tied']:>14,} | {p['total'] * 4 / 1024**2:9.2f} MB")

# %% [markdown]
# ## 🧠 Self-test
# <details><summary>1. List the layers of GPTModel in order.</summary>tok_emb + pos_emb → dropout → 12 TransformerBlocks → final LayerNorm → out_head (Linear 768 → 50,257).</details>
# <details><summary>2. Where does LayerNorm sit in GPT-2's block (pre or post)?</summary>Pre-LayerNorm: before attention and before the feed-forward network (the 2017 transformer normalized after).</details>
# <details><summary>3. Why does every block keep the shape (b, n, 768)?</summary>The shortcut adds the input to the output, so they must have the same shape; it also makes blocks stackable.</details>
# <details><summary>4. Which part holds the most parameters?</summary>The feed-forward layers (56.7M across 12 blocks), then the token embedding and the output head (38.6M each).</details>
# <details><summary>5. Why does the untrained model output 'Featureiman Byeswickattribute'?</summary>Random weights give essentially random logits; generation itself works, the model just knows nothing yet.</details>
#
# ## 🔗 Connect the dots
# - Uses chapter 2's embeddings and chapter 3's `MultiHeadAttention`.
# - Chapter 5 trains these exact weights, and loads OpenAI's into the same class.
# - Chapters 6 and 7 reuse `GPTModel` unchanged except for the output head (chapter 6).
#
# ## 📚 Go deeper
# - Book repo bonus: `ch04/03_kv-cache` (faster generation), `ch04/02_performance-analysis` (FLOPs), and the
#   modern-architecture folders `ch04/04_gqa` … `ch04/07_moe`
# - Sebastian Raschka, [*The Big LLM Architecture Comparison*](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) and the [LLM architecture gallery](https://sebastianraschka.com/llm-architecture-gallery/): what changed from GPT-2 to today's models (RMSNorm, RoPE, SwiGLU, GQA, MoE)
# - Brendan Bycroft's [3D LLM visualization](https://bbycroft.net/llm): fly through a GPT, layer by layer
# - Andrej Karpathy, *Let's build GPT: from scratch, in code, spelled out* (via [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero))
