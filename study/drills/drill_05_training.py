"""Drill 05 · Loss and generation (chapter 5). Rebuild from memory, then run:

    pytest study/drills -k training -v
"""
import torch


def calc_loss_batch(input_batch, target_batch, model, device):
    """Cross-entropy between the model's logits (b, n, V) and the targets (b, n).

    Move both batches to device; flatten logits to (b·n, V) and targets to (b·n)."""
    raise NotImplementedError("drill_05: calc_loss_batch")


def perplexity(loss: float) -> float:
    """Perplexity from a cross-entropy loss."""
    raise NotImplementedError("drill_05: perplexity")


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    """Generate max_new_tokens tokens after idx (b, n) and return the extended (b, n + new) tensor.

    Each step: crop idx to the last context_size tokens → logits of the last position (no gradients) →
    if top_k: set everything below the k-th largest logit to -inf → if temperature > 0: divide by it, softmax,
    sample with torch.multinomial(probs, num_samples=1); else argmax (keepdim) → stop if the token is eos_id
    → append.
    """
    raise NotImplementedError("drill_05: generate")
