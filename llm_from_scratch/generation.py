# Adapted from Sebastian Raschka's LLMs-from-scratch (https://github.com/rasbt/LLMs-from-scratch),
# Apache License 2.0, Copyright 2023-2026 Sebastian Raschka. Changed here: see NOTICE.md.
"""Chapters 4-5 - turning the model's scores (logits) into text, one token at a time.

    "Every effort moves you" -> model -> logits for the LAST position -> pick a token -> append
                             -> repeat with the longer sequence ...

Picking strategies:
    greedy       always the highest score (deterministic, repetitive)
    temperature  divide logits by T before softmax: T<1 sharper, T>1 flatter/more creative
    top-k        keep only the k best candidates, sample among them (avoids nonsense tail)
"""
from __future__ import annotations

import torch

# Section 5.3's toy example: 9-word vocabulary and next-token logits after "every effort moves you".
TOY_VOCAB = {"closer": 0, "every": 1, "effort": 2, "forward": 3, "inches": 4,
             "moves": 5, "pizza": 6, "toward": 7, "you": 8}
TOY_LOGITS = torch.tensor([4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79])


def text_to_token_ids(text: str, tokenizer) -> torch.Tensor:
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)  # add the batch dimension -> (1, n)


def token_ids_to_text(token_ids: torch.Tensor, tokenizer) -> str:
    return tokenizer.decode(token_ids.squeeze(0).tolist())  # remove the batch dimension


def generate_text_simple(model, idx, max_new_tokens: int, context_size: int):
    """Greedy decoding (book listing 4.8). ``idx``: (batch, n) token IDs."""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]        # crop to what the model can see
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]                # only the last position predicts the NEXT token
        probas = torch.softmax(logits, dim=-1)   # (not needed for argmax - shown for clarity)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def softmax_with_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.softmax(logits / temperature, dim=-1)


def top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Set everything below the k-th largest logit to -inf (so softmax gives it probability 0)."""
    top_logits, _ = torch.topk(logits, top_k)
    # FIX vs. printed book: `top_logits[:, -1]` has shape (batch,) and broadcasts wrongly when
    # batch > 1; `[..., -1:]` keeps shape (batch, 1). Identical results for batch size 1.
    min_val = top_logits[..., -1:]
    return torch.where(logits < min_val, torch.tensor(float("-inf"), device=logits.device), logits)


def generate(model, idx, max_new_tokens: int, context_size: int,
             temperature: float = 0.0, top_k: int | None = None, eos_id: int | None = None):
    """Decoding with temperature scaling and top-k sampling (book listing 5.4).

    temperature=0.0 means greedy. ``eos_id``: stop early once the model emits this token
    (e.g. 50256 = <|endoftext|>); like the book, the check is meant for batch size 1.
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        if top_k is not None:
            logits = top_k_filter(logits, top_k)
        if temperature > 0.0:
            probs = torch.softmax(logits / temperature, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        if eos_id is not None and bool((idx_next == eos_id).all()):
            break
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
