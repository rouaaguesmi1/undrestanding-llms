# Adapted from Sebastian Raschka's LLMs-from-scratch (https://github.com/rasbt/LLMs-from-scratch),
# Apache License 2.0, Copyright 2023-2026 Sebastian Raschka. Changed here: see NOTICE.md.
"""Chapter 4 - the GPT architecture.

    token IDs -> token embedding + positional embedding -> dropout
              -> 12 x TransformerBlock [ LayerNorm -> MultiHeadAttention -> dropout -> +shortcut
                                         LayerNorm -> FeedForward(GELU)  -> dropout -> +shortcut ]
              -> final LayerNorm -> linear output head -> logits (one score per vocabulary word)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadAttention

GPT_CONFIG_124M = {
    "vocab_size": 50257,     # BPE vocabulary of GPT-2
    "context_length": 1024,  # max tokens the model can look at (chapter 5 uses 256 to train faster)
    "emb_dim": 768,          # size of every token's vector
    "n_heads": 12,           # attention heads per block
    "n_layers": 12,          # transformer blocks
    "drop_rate": 0.1,        # dropout probability
    "qkv_bias": False,       # bias in the query/key/value projections (OpenAI's GPT-2 weights: True)
}

# The four sizes OpenAI released. Everything else is identical to GPT_CONFIG_124M.
GPT2_SIZES = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}


def gpt2_config(name: str = "gpt2-small (124M)", **overrides) -> dict:
    """Config for OpenAI's pretrained weights: context 1024 and qkv_bias=True."""
    cfg = {**GPT_CONFIG_124M, **GPT2_SIZES[name], "context_length": 1024, "qkv_bias": True}
    cfg.update(overrides)
    return cfg


class LayerNorm(nn.Module):
    """Rescale each token vector to mean 0 / variance 1, then apply a learned scale and shift.

    Keeps activations in a healthy range so deep stacks train stably. ``unbiased=False`` divides
    by n (not n-1), matching GPT-2; ``eps`` avoids division by zero.
    """

    def __init__(self, emb_dim: int):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """Smooth ReLU (tanh approximation used by GPT-2). Lets small negative values through."""

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    """Per-token MLP: expand 768 -> 3072, GELU, project back 3072 -> 768."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    """Attention (tokens talk to each other) + feed-forward (each token thinks alone).

    Pre-LayerNorm design: normalize *before* each sub-layer; the shortcut adds the sub-layer's
    input back to its output, giving gradients a direct path through the deep network.
    Input and output shapes are identical: (batch, tokens, emb_dim).
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        return x + shortcut


class GPTModel(nn.Module):
    """The full GPT-2-style model (book listing 4.7)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)                                      # (b, n, d)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))  # (n, d), broadcast
        x = self.drop_emb(tok_embeds + pos_embeds)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)                                                # (b, n, vocab)


# --------------------------------------------------------------------------------------
# Section 4.4 demo: why shortcut connections matter
# --------------------------------------------------------------------------------------
class ExampleDeepNeuralNetwork(nn.Module):
    """Five Linear+GELU layers, optionally with shortcuts (x + layer(x) when shapes match)."""

    def __init__(self, layer_sizes, use_shortcut: bool):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[i], layer_sizes[i + 1]), GELU())
            for i in range(len(layer_sizes) - 1)
        ])

    def forward(self, x):
        for layer in self.layers:
            layer_output = layer(x)
            x = x + layer_output if self.use_shortcut and x.shape == layer_output.shape else layer_output
        return x


def gradient_means(model: nn.Module, x: torch.Tensor) -> dict[str, float]:
    """Mean absolute gradient of each weight matrix after one backward pass (MSE vs target 0)."""
    output = model(x)
    loss = nn.MSELoss()(output, torch.tensor([[0.0]]))
    loss.backward()
    return {name: p.grad.abs().mean().item() for name, p in model.named_parameters() if "weight" in name}


# --------------------------------------------------------------------------------------
# Counting parameters - by formula and by brute force
# --------------------------------------------------------------------------------------
def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def model_memory_mb(model: nn.Module, bytes_per_param: int = 4) -> float:
    """float32 = 4 bytes per parameter. GPT-2 small: 163,009,536 x 4 B = 621.83 MB."""
    return count_parameters(model) * bytes_per_param / (1024 * 1024)


def param_breakdown(cfg: dict) -> dict[str, int]:
    """Where the parameters live, computed by formula (V=vocab, C=context, d=emb_dim, L=layers).

    attention per block   = 3*d*d (+3d qkv bias) + d*d + d     (W_q, W_k, W_v, out_proj)
    feed-forward per block= d*4d + 4d + 4d*d + d               (two Linear layers)
    layer norms per block = 2 * 2d                              (scale + shift, twice)
    """
    V, C, d, L = cfg["vocab_size"], cfg["context_length"], cfg["emb_dim"], cfg["n_layers"]
    attention = 3 * d * d + (3 * d if cfg.get("qkv_bias") else 0) + d * d + d
    feedforward = d * 4 * d + 4 * d + 4 * d * d + d
    norms = 2 * 2 * d
    block = attention + feedforward + norms
    parts = {
        "token_embedding": V * d,
        "positional_embedding": C * d,
        "attention_per_block": attention,
        "feedforward_per_block": feedforward,
        "layernorms_per_block": norms,
        "per_block": block,
        "all_blocks": L * block,
        "final_norm": 2 * d,
        "output_head": V * d,
    }
    parts["total"] = V * d + C * d + L * block + 2 * d + V * d
    parts["total_weight_tied"] = parts["total"] - V * d  # GPT-2 reuses tok_emb as the output head
    return parts
