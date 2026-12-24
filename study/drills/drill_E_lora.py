"""Drill E · LoRA (appendix E). Rebuild from memory, then run:

    pytest study/drills -k lora -v

Attribute names used by the tests: LoRALayer.A, LoRALayer.B, LoRALayer.alpha; LinearWithLoRA.linear,
LinearWithLoRA.lora.
"""
import math

import torch
import torch.nn as nn


class LoRALayer(nn.Module):
    """A: (in_dim, rank), Kaiming-uniform init (a = sqrt(5)); B: (rank, out_dim), zeros.
    forward(x) = alpha * (x @ A @ B)."""

    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        raise NotImplementedError("drill_E: LoRALayer.__init__")

    def forward(self, x):
        raise NotImplementedError("drill_E: LoRALayer.forward")


class LinearWithLoRA(nn.Module):
    """Wraps an existing nn.Linear: output = linear(x) + lora(x)."""

    def __init__(self, linear, rank, alpha):
        super().__init__()
        raise NotImplementedError("drill_E: LinearWithLoRA.__init__")

    def forward(self, x):
        raise NotImplementedError("drill_E: LinearWithLoRA.forward")


def replace_linear_with_lora(model, rank, alpha):
    """Recursively replace every nn.Linear inside model with LinearWithLoRA (in place)."""
    raise NotImplementedError("drill_E: replace_linear_with_lora")
