# Adapted from Sebastian Raschka's LLMs-from-scratch (https://github.com/rasbt/LLMs-from-scratch),
# Apache License 2.0, Copyright 2023-2026 Sebastian Raschka. Changed here: see NOTICE.md.
"""Appendix E - LoRA (low-rank adaptation): fine-tune 2% of the parameters, keep the rest frozen.

Instead of learning a full update dW (768 x 768 = 589,824 numbers) for a weight matrix W,
learn two thin matrices A (768 x r) and B (r x 768) and use dW = A @ B (rank r, e.g. r=16:
24,576 numbers). Output = x @ W  +  alpha * (x @ A @ B).

B starts at zero, so at the start of training the LoRA model computes EXACTLY what the
pretrained model computes; training then moves it away gently.

Note: the book scales the update by ``alpha``. The LoRA paper (Hu et al., 2021) and libraries
such as Hugging Face PEFT scale by ``alpha / rank``. With the book's rank=16, alpha=16 the two
differ by a factor 16; the book's choice is kept here so results match the book.
"""
from __future__ import annotations

import math

import torch


class LoRALayer(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float):
        super().__init__()
        self.A = torch.nn.Parameter(torch.empty(in_dim, rank))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # same init as nn.Linear
        self.B = torch.nn.Parameter(torch.zeros(rank, out_dim))  # zero -> no change at start
        self.alpha = alpha

    def forward(self, x):
        return self.alpha * (x @ self.A @ self.B)


class LinearWithLoRA(torch.nn.Module):
    """A frozen nn.Linear plus a trainable LoRA side path."""

    def __init__(self, linear: torch.nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)


def replace_linear_with_lora(model: torch.nn.Module, rank: int, alpha: float) -> None:
    """Recursively wrap every nn.Linear inside ``model`` with LinearWithLoRA (in place)."""
    for name, module in model.named_children():
        if isinstance(module, torch.nn.Linear):
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            replace_linear_with_lora(module, rank, alpha)


def lora_parameter_count(in_dim: int, out_dim: int, rank: int) -> int:
    return rank * (in_dim + out_dim)
