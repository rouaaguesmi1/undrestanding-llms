# Adapted from Sebastian Raschka's LLMs-from-scratch (https://github.com/rasbt/LLMs-from-scratch),
# Apache License 2.0, Copyright 2023-2026 Sebastian Raschka. Changed here: see NOTICE.md.
"""Chapter 3 - attention, built up in four steps.

    simple_attention      no weights: similarity = dot product        (section 3.3)
    SelfAttention_v1/v2   trainable query/key/value projections       (section 3.4)
    CausalAttention       + mask (no peeking at the future) + dropout (section 3.5)
    MultiHeadAttention    several attention "heads" in parallel       (section 3.6)

The one-sentence version: every token asks a question (query), every token advertises what it
contains (key); the match between question and advertisement (query . key) decides how much of
each token's content (value) flows into the asking token's new representation.

The order in which sub-modules are created matters for reproducing the book's printed numbers:
PyTorch draws random initial weights in creation order, after ``torch.manual_seed``.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# The 6-token toy sentence used throughout chapter 3 (3-dimensional embeddings).
EXAMPLE_WORDS = ["Your", "journey", "starts", "with", "one", "step"]
EXAMPLE_INPUTS = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your     (x^1)
     [0.55, 0.87, 0.66],  # journey  (x^2)
     [0.57, 0.85, 0.64],  # starts   (x^3)
     [0.22, 0.58, 0.33],  # with     (x^4)
     [0.77, 0.25, 0.10],  # one      (x^5)
     [0.05, 0.80, 0.55]]  # step     (x^6)
)


def simple_attention(inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention without trainable weights (section 3.3).

    Returns (context_vectors, attention_weights). Row i of the weights says how much token i
    "looks at" every token; each row sums to 1.
    """
    attn_scores = inputs @ inputs.T                    # (n, n) all pairwise dot products
    attn_weights = torch.softmax(attn_scores, dim=-1)  # normalize each row
    return attn_weights @ inputs, attn_weights        # weighted sum of the inputs


def causal_mask(num_tokens: int) -> torch.Tensor:
    """Boolean (n, n) matrix, True above the diagonal = "this is the future, hide it"."""
    return torch.triu(torch.ones(num_tokens, num_tokens, dtype=torch.bool), diagonal=1)


class SelfAttention_v1(nn.Module):
    """Scaled dot-product attention with raw weight matrices (book listing 3.1)."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x):
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value
        attn_scores = queries @ keys.T  # omega
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        return attn_weights @ values


class SelfAttention_v2(nn.Module):
    """Same computation with nn.Linear layers: better initialization, optional bias (listing 3.2)."""

    def __init__(self, d_in: int, d_out: int, qkv_bias: bool = False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        return attn_weights @ values


class CausalAttention(nn.Module):
    """Single-head causal self-attention for batches (listing 3.3).

    ``register_buffer`` stores the mask inside the module (moves with ``.to(device)``, saved in
    the state dict) without making it a trainable parameter.
    """

    def __init__(self, d_in: int, d_out: int, context_length: int, dropout: float, qkv_bias: bool = False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)  # transpose the last two dims, keep batch
        # -inf above the diagonal -> softmax turns it into exactly 0 attention to future tokens
        attn_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        return attn_weights @ values


class MultiHeadAttentionWrapper(nn.Module):
    """Multi-head attention the obvious way: several CausalAttention modules, outputs concatenated."""

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        self.heads = nn.ModuleList(
            [CausalAttention(d_in, d_out, context_length, dropout, qkv_bias) for _ in range(num_heads)]
        )

    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim=-1)


class MultiHeadAttention(nn.Module):
    """Efficient multi-head attention (listing 3.5) - the version used inside GPT.

    Instead of num_heads separate modules, use ONE big projection and split its output into
    heads with view/transpose. Shapes for x of shape (b, n, d_in):

        queries (b, n, d_out) -view-> (b, n, heads, head_dim) -transpose-> (b, heads, n, head_dim)
        scores  (b, heads, n, n)  =  queries @ keys^T
        context (b, heads, n, head_dim) -transpose-> (b, n, heads, head_dim) -view-> (b, n, d_out)
    """

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # mixes the heads' outputs back together
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)  # (b, heads, n, n)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)  # (b, n, heads, head_dim)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)
