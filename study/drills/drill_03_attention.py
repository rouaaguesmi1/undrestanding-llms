"""Drill 03 · Attention (chapter 3). Rebuild from memory, then run:

    pytest study/drills -k attention -v

Keep the attribute names (W_query, W_key, W_value, out_proj, dropout, mask): the tests load the reference
weights into your modules and compare outputs.
"""
import torch
import torch.nn as nn


def simple_attention(inputs: torch.Tensor):
    """Self-attention without trainable weights for a (n, d) tensor.

    Return (context, weights): weights (n, n) are the softmax of all pairwise dot products (row-wise),
    context (n, d) is weights @ inputs.
    """
    raise NotImplementedError("drill_03: simple_attention")


class CausalAttention(nn.Module):
    """Single-head causal self-attention for batches x of shape (b, n, d_in) → (b, n, d_out).

    __init__: three nn.Linear(d_in, d_out, bias=qkv_bias) named W_query, W_key, W_value; nn.Dropout(dropout);
              an upper-triangular mask of shape (context_length, context_length) stored with register_buffer.
    forward:  queries/keys/values → scores = queries @ keys.transpose(1, 2) → fill future positions with -inf
              (crop the mask to the n tokens of this batch) → softmax(scores / sqrt(d_k)) → dropout → @ values.
    """

    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        raise NotImplementedError("drill_03: CausalAttention.__init__")

    def forward(self, x):
        raise NotImplementedError("drill_03: CausalAttention.forward")


class MultiHeadAttention(nn.Module):
    """Efficient multi-head causal attention: (b, n, d_in) → (b, n, d_out).

    d_out must be divisible by num_heads; head_dim = d_out // num_heads.
    __init__: W_query, W_key, W_value as in CausalAttention, plus out_proj = nn.Linear(d_out, d_out),
              dropout, and the mask buffer.
    forward:  project → view as (b, n, num_heads, head_dim) → transpose to (b, num_heads, n, head_dim)
              → masked, scaled attention per head → transpose back → contiguous().view(b, n, d_out) → out_proj.
    """

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        raise NotImplementedError("drill_03: MultiHeadAttention.__init__")

    def forward(self, x):
        raise NotImplementedError("drill_03: MultiHeadAttention.forward")
