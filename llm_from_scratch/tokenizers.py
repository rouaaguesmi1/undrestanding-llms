# Adapted from Sebastian Raschka's LLMs-from-scratch (https://github.com/rasbt/LLMs-from-scratch),
# Apache License 2.0, Copyright 2023-2026 Sebastian Raschka. Changed here: see NOTICE.md.
"""Chapter 2 - turning text into integers.

Three tokenizers, from simplest to most realistic:

1. ``SimpleTokenizerV1``  word-level, crashes on unknown words          (book listing 2.3)
2. ``SimpleTokenizerV2``  word-level, maps unknown words to <|unk|>      (book listing 2.4)
3. ``TinyBPE``            a minimal *byte pair encoding* trainer/tokenizer. The book uses
                          OpenAI's ``tiktoken`` for BPE and skips how BPE works; this ~60-line
                          version shows the idea (GPT-2's real tokenizer = the same algorithm,
                          50,000 merges, trained on ~40 GB of web text).
"""
from __future__ import annotations

import re
from collections import Counter

# Split on punctuation, double dashes and whitespace, *keeping* the separators (the parentheses
# in the pattern make re.split return them too). Whitespace items are dropped afterwards.
SPLIT_PATTERN = r'([,.:;?_!"()\']|--|\s)'
# When decoding we join tokens with spaces, then remove the space in front of punctuation.
JOIN_PATTERN = r'\s+([,.:;?!"()\'])'

ENDOFTEXT = "<|endoftext|>"
UNK = "<|unk|>"


def split_text(text: str) -> list[str]:
    """'Hello, world. Is this-- a test?' -> ['Hello', ',', 'world', '.', 'Is', 'this', '--', 'a', 'test', '?']"""
    return [item.strip() for item in re.split(SPLIT_PATTERN, text) if item.strip()]


def build_vocab(tokens: list[str], special_tokens: tuple[str, ...] = (ENDOFTEXT, UNK)) -> dict[str, int]:
    """Sorted unique tokens -> integer IDs; special tokens are appended at the end (book: 1130, 1131)."""
    words = sorted(set(tokens))
    words.extend(t for t in special_tokens if t not in words)
    return {token: index for index, token in enumerate(words)}


class SimpleTokenizerV1:
    """Word-level tokenizer. ``encode`` raises KeyError for words that are not in the vocabulary."""

    def __init__(self, vocab: dict[str, int]):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}  # inverse vocabulary, for decoding

    def encode(self, text: str) -> list[int]:
        return [self.str_to_int[token] for token in split_text(text)]

    def decode(self, ids: list[int]) -> str:
        text = " ".join(self.int_to_str[i] for i in ids)
        return re.sub(JOIN_PATTERN, r"\1", text)


class SimpleTokenizerV2(SimpleTokenizerV1):
    """Like V1, but unknown words become the special token <|unk|> instead of crashing."""

    def encode(self, text: str) -> list[int]:
        tokens = [t if t in self.str_to_int else UNK for t in split_text(text)]
        return [self.str_to_int[token] for token in tokens]


# --------------------------------------------------------------------------------------
# Bonus: byte pair encoding (BPE) from scratch
# --------------------------------------------------------------------------------------
# GPT-2 first splits text into "words" that keep their leading space (" the", " cat", "!"),
# so merges never cross word boundaries. That is why GPT-2 tokens often start with a space.
_PRETOKENIZE = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of ``pair`` in ``ids`` by ``new_id``."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class TinyBPE:
    """Minimal byte-level BPE.

    Training starts from the 256 possible byte values and repeatedly merges the most frequent
    adjacent pair into a new token, until ``vocab_size`` tokens exist. Because every string is
    made of bytes, *any* text can be encoded: unknown words simply fall back to smaller pieces,
    which is why GPT-2 needs no <|unk|> token (book section 2.5, figure 2.11).
    """

    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> "TinyBPE":
        chunks = [list(chunk.encode("utf-8")) for chunk in _PRETOKENIZE.findall(text)]
        for new_id in range(256, vocab_size):
            counts = Counter()
            for ids in chunks:
                counts.update(zip(ids, ids[1:]))
            if not counts:
                break
            pair = max(counts, key=counts.get)  # most frequent adjacent pair
            chunks = [_merge(ids, pair, new_id) for ids in chunks]
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose:
                print(f"merge #{new_id - 255:>3}: {self.vocab[pair[0]]!r} + {self.vocab[pair[1]]!r}"
                      f" -> {self.vocab[new_id]!r}  (seen {counts[pair]}x)")
        return self

    def encode(self, text: str) -> list[int]:
        out = []
        for chunk in _PRETOKENIZE.findall(text):
            ids = list(chunk.encode("utf-8"))
            while len(ids) >= 2:
                # apply the merge that was learned *earliest* first, exactly like training did
                pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
                if pair not in self.merges:
                    break
                ids = _merge(ids, pair, self.merges[pair])
            out.extend(ids)
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def token_strings(self, ids: list[int]) -> list[str]:
        """Human-readable pieces, e.g. ['The', ' qu', 'ick'] - handy for visualizing a split."""
        return [self.vocab[i].decode("utf-8", errors="replace") for i in ids]
