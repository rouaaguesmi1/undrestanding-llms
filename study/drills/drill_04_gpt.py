"""Drill 04 · The GPT model (chapter 4). Rebuild from memory, then run:

    pytest study/drills -k gpt -v

Use these attribute names (the tests load the reference weights into your model):
    LayerNorm: scale, shift            FeedForward: layers (an nn.Sequential)
    TransformerBlock: att, ff, norm1, norm2, drop_shortcut
    GPTModel: tok_emb, pos_emb, drop_emb, trf_blocks (nn.Sequential), final_norm, out_head (no bias)
cfg keys: vocab_size, context_length, emb_dim, n_heads, n_layers, drop_rate, qkv_bias.
"""
import torch
import torch.nn as nn

from llm_from_scratch.attention import MultiHeadAttention   # given, so a bug in drill 03 cannot break this one


class LayerNorm(nn.Module):
    """Normalize the last dimension to mean 0 / variance 1 (biased variance, eps = 1e-5), then scale and shift.
    scale starts at ones, shift at zeros, both trainable."""

    def __init__(self, emb_dim):
        super().__init__()
        raise NotImplementedError("drill_04: LayerNorm.__init__")

    def forward(self, x):
        raise NotImplementedError("drill_04: LayerNorm.forward")


class GELU(nn.Module):
    """The tanh approximation: 0.5 x (1 + tanh(sqrt(2/π) (x + 0.044715 x³)))."""

    def forward(self, x):
        raise NotImplementedError("drill_04: GELU.forward")


class FeedForward(nn.Module):
    """Linear(emb_dim → 4·emb_dim) → GELU → Linear(4·emb_dim → emb_dim), stored as self.layers."""

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("drill_04: FeedForward.__init__")

    def forward(self, x):
        raise NotImplementedError("drill_04: FeedForward.forward")


class TransformerBlock(nn.Module):
    """Pre-LayerNorm block: two residual branches (attention, then feed-forward), each with dropout."""

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("drill_04: TransformerBlock.__init__")

    def forward(self, x):
        raise NotImplementedError("drill_04: TransformerBlock.forward")


class GPTModel(nn.Module):
    """Token + positional embeddings → dropout → n_layers blocks → final norm → output head (logits)."""

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("drill_04: GPTModel.__init__")

    def forward(self, in_idx):
        raise NotImplementedError("drill_04: GPTModel.forward")
