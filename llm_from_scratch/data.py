# Adapted from Sebastian Raschka's LLMs-from-scratch (https://github.com/rasbt/LLMs-from-scratch),
# Apache License 2.0, Copyright 2023-2026 Sebastian Raschka. Changed here: see NOTICE.md.
"""Chapter 2 - from one long text to (input, target) training pairs.

The trick behind LLM pretraining: the *labels come from the text itself*. Slide a window over
the token IDs; the target is the input shifted one position to the right.

    tokens : [ 40, 367, 2885, 1464, 1807, ... ]
    input  : [ 40, 367, 2885, 1464]
    target : [367, 2885, 1464, 1807]      <- "predict the next token" at every position
"""
from __future__ import annotations

from pathlib import Path

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

from .paths import DATA_DIR, download_file

VERDICT_URL = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
               "ch02/01_main-chapter-code/the-verdict.txt")


def load_the_verdict(path: Path | str | None = None) -> str:
    """Edith Wharton's short story "The Verdict" (1908, public domain): 20,479 characters, 5,145 GPT-2 tokens."""
    path = Path(path) if path else DATA_DIR / "the-verdict.txt"
    if not path.exists():
        download_file(VERDICT_URL, path)
    return path.read_text(encoding="utf-8")


class GPTDatasetV1(Dataset):
    """Chunks one long text into overlapping (input, target) windows (book listing 2.5).

    ``max_length``: tokens per training example (the context length the model sees).
    ``stride``:     how far the window moves between examples. stride == max_length means no
                    overlap (each token used once per epoch); stride < max_length means overlap.
    """

    def __init__(self, txt: str, tokenizer, max_length: int, stride: int):
        self.input_ids, self.target_ids = [], []
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]  # same window, shifted by one
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt: str, batch_size: int = 4, max_length: int = 256, stride: int = 128,
                         shuffle: bool = True, drop_last: bool = True, num_workers: int = 0) -> DataLoader:
    """Book listing 2.6: GPT-2 tokenizer + GPTDatasetV1 + PyTorch DataLoader.

    ``drop_last=True`` drops a final, smaller batch, which would otherwise cause a loss spike.
    """
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, num_workers=num_workers)
