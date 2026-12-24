"""Drill D · Learning-rate schedule and gradient clipping (appendix D). Rebuild from memory, then run:

    pytest study/drills -k schedule -v
"""
import torch


def lr_at_step(step, total_steps, warmup_steps, peak_lr, initial_lr=3e-5, min_lr=1e-6) -> float:
    """Linear warmup from initial_lr to peak_lr over warmup_steps, then cosine decay to min_lr at the end.

    During warmup the increment per step is (peak_lr - initial_lr) / warmup_steps.
    Afterwards progress = (step - warmup_steps) / (total_steps - warmup_steps).
    """
    raise NotImplementedError("drill_D: lr_at_step")


def clip_grad_norm(parameters, max_norm: float) -> float:
    """Your own clip_grad_norm_: compute the L2 norm of ALL gradients together; if it exceeds max_norm,
    multiply every gradient by max_norm / norm (in place). Return the norm before clipping as a float.
    Skip parameters whose .grad is None. (parameters may be a generator: make a list if you loop twice.)"""
    raise NotImplementedError("drill_D: clip_grad_norm")
