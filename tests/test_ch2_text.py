"""Chapter 2: tokenization and data loading reproduce the book's printed numbers."""
import torch

from llm_from_scratch.data import create_dataloader_v1
from llm_from_scratch.tokenizers import SimpleTokenizerV1, SimpleTokenizerV2, TinyBPE, build_vocab, split_text


def test_vocab_and_simple_tokenizers(verdict):
    tokens = split_text(verdict)
    assert len(tokens) == 4690
    vocab = build_vocab(tokens)
    assert len(vocab) == 1132 and vocab["<|endoftext|>"] == 1130 and vocab["<|unk|>"] == 1131

    v1 = SimpleTokenizerV1(vocab)
    text = '"It\'s the last he painted, you know," Mrs. Gisburn said with pardonable pride.'
    ids = v1.encode(text)
    assert ids == [1, 56, 2, 850, 988, 602, 533, 746, 5, 1126, 596, 5, 1, 67, 7, 38, 851, 1108, 754, 793, 7]
    assert v1.decode(ids) == '" It\' s the last he painted, you know," Mrs. Gisburn said with pardonable pride.'  # not a perfect round trip

    v2 = SimpleTokenizerV2(vocab)
    text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of the palace."
    ids = v2.encode(text)
    assert ids == [1131, 5, 355, 1126, 628, 975, 10, 1130, 55, 988, 956, 984, 722, 988, 1131, 7]
    assert v2.decode(ids) == "<|unk|>, do you like tea? <|endoftext|> In the sunlit terraces of the <|unk|>."


def test_gpt2_bpe(tokenizer, verdict):
    text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace."
    ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    assert ids[:9] == [15496, 11, 466, 345, 588, 8887, 30, 220, 50256]
    assert tokenizer.decode(ids) == text
    assert len(tokenizer.encode(verdict)) == 5145


def test_tiny_bpe_roundtrip(verdict):
    bpe = TinyBPE().train(verdict[:3000], vocab_size=300)
    assert len(bpe.merges) == 44
    sample = "Every effort moves you, Akwirw ier!"  # includes made-up words
    assert bpe.decode(bpe.encode(sample)) == sample
    assert len(bpe.encode(verdict[:3000])) < len(verdict[:3000].encode("utf-8"))  # it compresses


def test_sliding_window_dataloader(verdict):
    loader = create_dataloader_v1(verdict, batch_size=1, max_length=4, stride=1, shuffle=False)
    it = iter(loader)
    x, y = next(it)
    assert x.tolist() == [[40, 367, 2885, 1464]] and y.tolist() == [[367, 2885, 1464, 1807]]
    x, y = next(it)
    assert x.tolist() == [[367, 2885, 1464, 1807]] and y.tolist() == [[2885, 1464, 1807, 3619]]

    loader = create_dataloader_v1(verdict, batch_size=8, max_length=4, stride=4, shuffle=False)
    x, _ = next(iter(loader))
    assert x[1].tolist() == [1807, 3619, 402, 271]


def test_embedding_layer_init():
    torch.manual_seed(123)
    emb = torch.nn.Embedding(6, 3)
    assert torch.allclose(emb.weight[0], torch.tensor([0.3374, -0.1778, -0.1690]), atol=1e-4)
    assert torch.equal(emb(torch.tensor([3])), emb.weight[3:4])  # an embedding is a row lookup
