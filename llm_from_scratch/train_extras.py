# Adapted from Sebastian Raschka's LLMs-from-scratch (https://github.com/rasbt/LLMs-from-scratch),
# Apache License 2.0, Copyright 2023-2026 Sebastian Raschka. Changed here: see NOTICE.md.
"""Appendix D - three upgrades to the training loop: warmup, cosine decay, gradient clipping.

    learning rate
      peak |      ____
           |     /    ``--._
           |    /           ``-._
      init |___/                 ``--.___ min
           +--warmup--+------cosine decay------> step

Warmup: start with tiny steps while the weights are still random (big early updates are unstable).
Cosine decay: shrink the learning rate smoothly so training settles into a good minimum.
Gradient clipping: if the gradient vector is longer than max_norm, scale it down to max_norm.
"""
from __future__ import annotations

import math

import torch

from .train import calc_loss_batch, evaluate_model, generate_and_print_sample


def lr_at_step(step: int, total_steps: int, warmup_steps: int, peak_lr: float,
               initial_lr: float = 3e-5, min_lr: float = 1e-6) -> float:
    """Linear warmup from initial_lr to peak_lr, then cosine decay from peak_lr to min_lr."""
    if step < warmup_steps:
        return initial_lr + step * (peak_lr - initial_lr) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def find_highest_gradient(model) -> torch.Tensor:
    """Largest single gradient value in the model (to see clipping in action)."""
    max_grad = None
    for param in model.parameters():
        if param.grad is not None:
            grad_max = param.grad.data.flatten().max()
            if max_grad is None or grad_max > max_grad:
                max_grad = grad_max
    return max_grad


def train_model(model, train_loader, val_loader, optimizer, device, n_epochs, eval_freq, eval_iter,
                start_context, tokenizer, warmup_steps, initial_lr=3e-05, min_lr=1e-6, book_clipping=False):
    """The appendix D training loop. The peak learning rate is the one set in the optimizer.

    ``book_clipping=True`` restores the printed book's clipping condition (``global_step > warmup_steps``),
    which reproduces the book's log digit for digit; the default clips one step earlier (see the fix below).
    """
    train_losses, val_losses, track_tokens_seen, track_lrs = [], [], [], []
    tokens_seen, global_step = 0, -1
    peak_lr = optimizer.param_groups[0]["lr"]
    total_training_steps = len(train_loader) * n_epochs

    for epoch in range(n_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            global_step += 1

            lr = lr_at_step(global_step, total_training_steps, warmup_steps, peak_lr, initial_lr, min_lr)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            track_lrs.append(lr)

            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()

            # FIX vs. printed book: the book uses `global_step > warmup_steps`, which skips
            # clipping on the first post-warmup step. Clip from the first step after warmup.
            past_warmup = global_step > warmup_steps if book_clipping else global_step >= warmup_steps
            if past_warmup:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            tokens_seen += input_batch.numel()

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch + 1} (Iter {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen, track_lrs
