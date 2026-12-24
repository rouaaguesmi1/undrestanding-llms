"""Drill 02 · Text to tensors (chapter 2). Rebuild from memory, then run:

    pytest study/drills -k text -v

Rules of the game: no peeking at llm_from_scratch/ or the notebooks until the tests pass or you are truly
stuck. Stuck? Search a concept instead of copying code:  python study/search.py sliding window
"""
import re

import torch
from torch.utils.data import Dataset

SPLIT_PATTERN = r'([,.:;?_!"()\']|--|\s)'   # given: the regex that splits text into tokens


class SimpleTokenizerV2:
    """Encode text to IDs and back, mapping unknown words to <|unk|>.

    vocab: dict token -> id (contains "<|unk|>" and "<|endoftext|>").
    encode: split with SPLIT_PATTERN, strip items, drop empty ones, replace unknown tokens by "<|unk|>",
            look up the IDs.
    decode: join the tokens with spaces, then remove the space before punctuation
            (hint: re.sub(r'\\s+([,.?!"()\'])', r'\\1', text)).
    """

    def __init__(self, vocab: dict):
        raise NotImplementedError("drill_02: SimpleTokenizerV2.__init__ (keep str_to_int and int_to_str)")

    def encode(self, text: str) -> list:
        raise NotImplementedError("drill_02: SimpleTokenizerV2.encode")

    def decode(self, ids: list) -> str:
        raise NotImplementedError("drill_02: SimpleTokenizerV2.decode")


class GPTDatasetV1(Dataset):
    """Sliding-window dataset: input_ids[i] and target_ids[i] are tensors of max_length token IDs.

    Tokenize the whole text once (allowed_special={"<|endoftext|>"}), then for every start position
    0, stride, 2*stride, ... while start + max_length < len(token_ids): input = ids[start : start+max_length],
    target = the same window shifted right by one token.
    """

    def __init__(self, txt: str, tokenizer, max_length: int, stride: int):
        raise NotImplementedError("drill_02: GPTDatasetV1.__init__")

    def __len__(self):
        raise NotImplementedError("drill_02: GPTDatasetV1.__len__")

    def __getitem__(self, idx):
        raise NotImplementedError("drill_02: GPTDatasetV1.__getitem__")


def input_embeddings(token_ids: torch.Tensor, tok_emb: torch.nn.Embedding, pos_emb: torch.nn.Embedding):
    """token_ids: (batch, n). Return token embeddings + positional embeddings: (batch, n, emb_dim).

    The positions are 0, 1, ..., n-1 (hint: torch.arange).
    """
    raise NotImplementedError("drill_02: input_embeddings")
