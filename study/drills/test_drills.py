"""Checks for the rebuild-from-memory drills. A drill you have not attempted yet is SKIPPED, not failed.

    pytest study/drills -v                      # every drill
    pytest study/drills -k attention -v         # one drill (text, attention, gpt, training, classify,
                                                #            instruct, schedule, lora)
    DRILLS_REFERENCE=1 pytest study/drills      # run the checks against the repo's reference code
                                                # (this is how the checks themselves are tested)

Most checks load the reference model's weights into your module and compare outputs, so your code must
compute the same function as the book's, with the same attribute names.
"""
from __future__ import annotations

import copy
import importlib
import math
import os
import sys
from pathlib import Path

import pytest
import tiktoken
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]

from llm_from_scratch import attention as ref_attention  # noqa: E402
from llm_from_scratch import data as ref_data  # noqa: E402
from llm_from_scratch import generation as ref_generation  # noqa: E402
from llm_from_scratch import instruct as ref_instruct  # noqa: E402
from llm_from_scratch import lora as ref_lora  # noqa: E402
from llm_from_scratch import model as ref_model  # noqa: E402
from llm_from_scratch import tokenizers as ref_tokenizers  # noqa: E402
from llm_from_scratch import train as ref_train  # noqa: E402
from llm_from_scratch import train_extras as ref_extras  # noqa: E402

REFERENCE = os.environ.get("DRILLS_REFERENCE") == "1"
SMALL_CFG = {"vocab_size": 100, "context_length": 16, "emb_dim": 32, "n_heads": 4, "n_layers": 2,
             "drop_rate": 0.1, "qkv_bias": False}


# Reference versions of the drill helpers that have no direct counterpart in llm_from_scratch.
def _ref_input_embeddings(token_ids, tok_emb, pos_emb):
    return tok_emb(token_ids) + pos_emb(torch.arange(token_ids.shape[1], device=token_ids.device))


def _ref_perplexity(loss):
    return math.exp(loss)


def _ref_add_classification_head(model, num_classes=2):
    for p in model.parameters():
        p.requires_grad = False
    model.out_head = nn.Linear(model.out_head.in_features, num_classes)
    for p in list(model.trf_blocks[-1].parameters()) + list(model.final_norm.parameters()):
        p.requires_grad = True
    return model


def _ref_classify(model, token_ids, max_length, pad_token_id=50256):
    model.eval()
    length = min(max_length, model.pos_emb.weight.shape[0])
    ids = token_ids[:length]
    ids = ids + [pad_token_id] * (length - len(ids))
    with torch.no_grad():
        logits = model(torch.tensor(ids).unsqueeze(0))[:, -1, :]
    return int(torch.argmax(logits, dim=-1).item())


def _ref_clip_grad_norm(parameters, max_norm):
    params = [p for p in parameters if p.grad is not None]
    norm = torch.sqrt(sum((p.grad ** 2).sum() for p in params))
    if norm > max_norm:
        for p in params:
            p.grad.mul_(max_norm / norm)
    return float(norm)


REFERENCES = {
    "drill_02_text": {"SimpleTokenizerV2": ref_tokenizers.SimpleTokenizerV2, "GPTDatasetV1": ref_data.GPTDatasetV1,
                      "input_embeddings": _ref_input_embeddings},
    "drill_03_attention": {"simple_attention": ref_attention.simple_attention,
                           "CausalAttention": ref_attention.CausalAttention,
                           "MultiHeadAttention": ref_attention.MultiHeadAttention},
    "drill_04_gpt": {name: getattr(ref_model, name)
                     for name in ("LayerNorm", "GELU", "FeedForward", "TransformerBlock", "GPTModel")},
    "drill_05_training": {"calc_loss_batch": ref_train.calc_loss_batch, "perplexity": _ref_perplexity,
                          "generate": ref_generation.generate},
    "drill_06_classify": {"add_classification_head": _ref_add_classification_head, "classify": _ref_classify},
    "drill_07_instruct": {"format_input": ref_instruct.format_input,
                          "custom_collate_fn": ref_instruct.custom_collate_fn},
    "drill_D_schedule": {"lr_at_step": ref_extras.lr_at_step, "clip_grad_norm": _ref_clip_grad_norm},
    "drill_E_lora": {"LoRALayer": ref_lora.LoRALayer, "LinearWithLoRA": ref_lora.LinearWithLoRA,
                     "replace_linear_with_lora": ref_lora.replace_linear_with_lora},
}


def get(drill: str, name: str):
    if REFERENCE:
        return REFERENCES[drill][name]
    return getattr(importlib.import_module(drill), name)


def attempt(fn, *args, **kwargs):
    """Call the learner's code; an untouched drill (NotImplementedError) skips the test."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as err:
        pytest.skip(f"not attempted yet: {err}")


def copy_linear(dst: nn.Linear, src: nn.Linear):
    with torch.no_grad():
        dst.weight.copy_(src.weight)
        if src.bias is not None:
            dst.bias.copy_(src.bias)


# ------------------------------------------------------------------------------------- drill 02: text
def test_text_tokenizer():
    text = ref_data.load_the_verdict()
    vocab = ref_tokenizers.build_vocab(ref_tokenizers.split_text(text))
    reference = ref_tokenizers.SimpleTokenizerV2(vocab)
    mine = attempt(get("drill_02_text", "SimpleTokenizerV2"), vocab)
    sample = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of the palace."
    ids = attempt(mine.encode, sample)
    assert ids == reference.encode(sample), "encode differs (unknown words → <|unk|>?)"
    assert attempt(mine.decode, ids) == reference.decode(ids), "decode differs (space before punctuation?)"


def test_text_dataset():
    tokenizer = tiktoken.get_encoding("gpt2")
    text = ref_data.load_the_verdict()[:3000]
    reference = ref_data.GPTDatasetV1(text, tokenizer, max_length=8, stride=5)
    mine = attempt(get("drill_02_text", "GPTDatasetV1"), text, tokenizer, 8, 5)
    assert attempt(len, mine) == len(reference), "number of windows differs"
    for i in (0, 1, len(reference) - 1):
        x, y = attempt(mine.__getitem__, i)
        rx, ry = reference[i]
        assert torch.equal(torch.as_tensor(x), rx), f"input {i} differs"
        assert torch.equal(torch.as_tensor(y), ry), f"target {i} differs (shifted by one?)"


def test_text_input_embeddings():
    torch.manual_seed(0)
    tok_emb, pos_emb = nn.Embedding(50, 8), nn.Embedding(6, 8)
    ids = torch.randint(0, 50, (3, 6))
    out = attempt(get("drill_02_text", "input_embeddings"), ids, tok_emb, pos_emb)
    assert out.shape == (3, 6, 8)
    assert torch.allclose(out, _ref_input_embeddings(ids, tok_emb, pos_emb))


# ------------------------------------------------------------------------------------- drill 03: attention
def test_attention_simple():
    context, weights = attempt(get("drill_03_attention", "simple_attention"), ref_attention.EXAMPLE_INPUTS)
    ref_context, ref_weights = ref_attention.simple_attention(ref_attention.EXAMPLE_INPUTS)
    assert torch.allclose(weights, ref_weights, atol=1e-6)
    assert torch.allclose(context, ref_context, atol=1e-6)
    assert torch.allclose(context[1], torch.tensor([0.4419, 0.6515, 0.5683]), atol=1e-4)


def test_attention_causal():
    torch.manual_seed(123)
    reference = ref_attention.CausalAttention(3, 2, context_length=6, dropout=0.0)
    mine = attempt(get("drill_03_attention", "CausalAttention"), 3, 2, 6, 0.0)
    for name in ("W_query", "W_key", "W_value"):
        copy_linear(getattr(mine, name), getattr(reference, name))
    batch = torch.stack([ref_attention.EXAMPLE_INPUTS, ref_attention.EXAMPLE_INPUTS])
    out = attempt(mine, batch)
    assert out.shape == (2, 6, 2)
    assert torch.allclose(out, reference(batch), atol=1e-6)
    changed = batch.clone()
    changed[:, -1] += 1.0
    assert torch.allclose(mine(changed)[:, :-1], out[:, :-1], atol=1e-6), "earlier tokens see the future"
    assert torch.allclose(mine(batch[:, :4]), reference(batch[:, :4]), atol=1e-6), "mask not cropped to n tokens"


def test_attention_multihead():
    torch.manual_seed(123)
    reference = ref_attention.MultiHeadAttention(8, 12, context_length=10, dropout=0.0, num_heads=3)
    mine = attempt(get("drill_03_attention", "MultiHeadAttention"), 8, 12, 10, 0.0, 3)
    for name in ("W_query", "W_key", "W_value", "out_proj"):
        copy_linear(getattr(mine, name), getattr(reference, name))
    x = torch.randn(2, 7, 8)
    out = attempt(mine, x)
    assert out.shape == (2, 7, 12)
    assert torch.allclose(out, reference(x), atol=1e-5)


# ------------------------------------------------------------------------------------- drill 04: gpt
def test_gpt_layernorm():
    x = torch.randn(2, 3, 16)
    ln = attempt(get("drill_04_gpt", "LayerNorm"), 16)
    out = attempt(ln, x)
    assert torch.allclose(out.mean(-1), torch.zeros(2, 3), atol=1e-5)
    assert torch.allclose(out, ref_model.LayerNorm(16)(x), atol=1e-5)
    assert {n for n, _ in ln.named_parameters()} == {"scale", "shift"}


def test_gpt_gelu():
    x = torch.linspace(-4, 4, 50)
    gelu = attempt(get("drill_04_gpt", "GELU"))
    assert torch.allclose(attempt(gelu, x), ref_model.GELU()(x), atol=1e-6)


def test_gpt_feedforward():
    torch.manual_seed(0)
    reference = ref_model.FeedForward(SMALL_CFG)
    mine = attempt(get("drill_04_gpt", "FeedForward"), SMALL_CFG)
    mine.load_state_dict(reference.state_dict())
    x = torch.randn(2, 5, 32)
    assert torch.allclose(attempt(mine, x), reference(x), atol=1e-6)


def test_gpt_block():
    torch.manual_seed(0)
    reference = ref_model.TransformerBlock(SMALL_CFG).eval()
    mine = attempt(get("drill_04_gpt", "TransformerBlock"), SMALL_CFG)
    mine.load_state_dict(reference.state_dict())
    mine.eval()
    x = torch.randn(2, 5, 32)
    assert torch.allclose(attempt(mine, x), reference(x), atol=1e-5)


def test_gpt_model():
    torch.manual_seed(0)
    reference = ref_model.GPTModel(SMALL_CFG).eval()
    mine = attempt(get("drill_04_gpt", "GPTModel"), SMALL_CFG)
    assert sum(p.numel() for p in mine.parameters()) == sum(p.numel() for p in reference.parameters())
    mine.load_state_dict(reference.state_dict())
    mine.eval()
    idx = torch.randint(0, 100, (2, 9))
    out = attempt(mine, idx)
    assert out.shape == (2, 9, 100)
    assert torch.allclose(out, reference(idx), atol=1e-5)


# ------------------------------------------------------------------------------------- drill 05: training
def test_training_loss_and_perplexity():
    torch.manual_seed(0)
    model = ref_model.GPTModel(SMALL_CFG).eval()
    x, y = torch.randint(0, 100, (2, 8)), torch.randint(0, 100, (2, 8))
    loss = attempt(get("drill_05_training", "calc_loss_batch"), x, y, model, "cpu")
    assert torch.allclose(loss, ref_train.calc_loss_batch(x, y, model, "cpu"))
    ppl = attempt(get("drill_05_training", "perplexity"), 10.794)
    assert math.isclose(float(ppl), math.exp(10.794), rel_tol=1e-6)


def test_training_generate():
    generate = get("drill_05_training", "generate")
    torch.manual_seed(0)
    model = ref_model.GPTModel(SMALL_CFG).eval()
    idx = torch.randint(0, 100, (2, 5))
    greedy = attempt(generate, model, idx, 6, 16)
    assert torch.equal(greedy, ref_generation.generate(model, idx, 6, 16)), "greedy decoding differs"
    torch.manual_seed(42)
    mine = generate(model, idx, 6, 16, temperature=1.4, top_k=5)
    torch.manual_seed(42)
    assert torch.equal(mine, ref_generation.generate(model, idx, 6, 16, temperature=1.4, top_k=5)), \
        "sampling differs (top-k mask, temperature, or one multinomial call per step?)"
    assert generate(model, torch.randint(0, 100, (1, 20)), 3, 16).shape == (1, 23), "crop the context"
    first = int(greedy[0, 5])
    assert torch.equal(generate(model, idx[:1], 5, 16, eos_id=first), idx[:1]), "stop at eos_id"


# ------------------------------------------------------------------------------------- drill 06: classify
def test_classify_head():
    torch.manual_seed(0)
    model = ref_model.GPTModel(SMALL_CFG)
    attempt(get("drill_06_classify", "add_classification_head"), model, 2)
    assert model.out_head.out_features == 2
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    expected = {n for n, _ in model.named_parameters() if n.startswith(("trf_blocks.1.", "final_norm.", "out_head."))}
    assert trainable == expected


def test_classify_predict():
    classify = get("drill_06_classify", "classify")
    torch.manual_seed(0)
    model = ref_model.GPTModel(SMALL_CFG)
    model.out_head = nn.Linear(32, 2)
    ids = list(range(1, 12))
    assert attempt(classify, model, ids, 14, 99) == _ref_classify(model, ids, 14, 99)
    long_ids = list(range(1, 40))
    assert classify(model, long_ids, 30, 99) == _ref_classify(model, long_ids, 30, 99), "truncate to the context"


# ------------------------------------------------------------------------------------- drill 07: instruct
def test_instruct_format():
    fmt = get("drill_07_instruct", "format_input")
    with_input = {"instruction": "Rewrite in passive voice.", "input": "The cat ate the fish.", "output": "-"}
    without = {"instruction": "Name a primary color.", "input": "", "output": "-"}
    assert attempt(fmt, with_input) == ref_instruct.format_input(with_input)
    assert fmt(without) == ref_instruct.format_input(without)


def test_instruct_collate():
    collate = get("drill_07_instruct", "custom_collate_fn")
    batch = [[0, 1, 2, 3, 4], [5, 6], [7, 8, 9]]
    inputs, targets = attempt(collate, batch)
    ref_inputs, ref_targets = ref_instruct.custom_collate_fn(batch)
    assert torch.equal(inputs, ref_inputs), "inputs differ (padding?)"
    assert torch.equal(targets, ref_targets), "targets differ (shift by one, keep the first pad, -100 after)"
    inputs, targets = collate(batch, allowed_max_length=3)
    ref_inputs, ref_targets = ref_instruct.custom_collate_fn(batch, allowed_max_length=3)
    assert torch.equal(inputs, ref_inputs) and torch.equal(targets, ref_targets), "allowed_max_length"


# ------------------------------------------------------------------------------------- drill D: schedule
def test_schedule_lr():
    lr_at_step = get("drill_D_schedule", "lr_at_step")
    args = dict(total_steps=135, warmup_steps=27, peak_lr=0.01, initial_lr=1e-4, min_lr=1e-5)
    for step in range(135):
        mine = attempt(lr_at_step, step, **args)
        assert math.isclose(mine, ref_extras.lr_at_step(step, **args), rel_tol=1e-9, abs_tol=1e-15), f"step {step}"


def test_schedule_clipping():
    clip = get("drill_D_schedule", "clip_grad_norm")
    torch.manual_seed(0)
    mine_model = nn.Sequential(nn.Linear(10, 5), nn.Linear(5, 2))
    ref_model_ = copy.deepcopy(mine_model)
    x = torch.randn(4, 10)
    for m in (mine_model, ref_model_):
        (m(x) ** 2).sum().backward()
    norm = attempt(clip, list(mine_model.parameters()), 0.5)
    ref_norm = torch.nn.utils.clip_grad_norm_(ref_model_.parameters(), 0.5)
    assert math.isclose(float(norm), float(ref_norm), rel_tol=1e-5), "return the norm before clipping"
    for p, q in zip(mine_model.parameters(), ref_model_.parameters()):
        assert torch.allclose(p.grad, q.grad, rtol=1e-4, atol=1e-7)


# ------------------------------------------------------------------------------------- drill E: lora
def test_lora_layer():
    LoRALayer, LinearWithLoRA = get("drill_E_lora", "LoRALayer"), get("drill_E_lora", "LinearWithLoRA")
    torch.manual_seed(0)
    layer = attempt(LoRALayer, 6, 4, 2, 8)
    assert tuple(layer.A.shape) == (6, 2) and tuple(layer.B.shape) == (2, 4)
    assert torch.count_nonzero(layer.B) == 0, "B must start at zero"
    x = torch.randn(3, 6)
    assert torch.allclose(attempt(layer, x), torch.zeros(3, 4))
    with torch.no_grad():
        layer.B.normal_()
    assert torch.allclose(layer(x), 8 * (x @ layer.A @ layer.B), atol=1e-5)
    linear = nn.Linear(6, 4)
    wrapped = attempt(LinearWithLoRA, linear, 2, 8)
    assert torch.allclose(attempt(wrapped, x), linear(x), atol=1e-6), "with B = 0 the output must not change"


def test_lora_replace():
    replace = get("drill_E_lora", "replace_linear_with_lora")
    LinearWithLoRA = get("drill_E_lora", "LinearWithLoRA")
    torch.manual_seed(0)
    model = ref_model.GPTModel(SMALL_CFG).eval()
    original = copy.deepcopy(model)
    reference = copy.deepcopy(model)
    for m in (model, reference):
        for p in m.parameters():
            p.requires_grad = False
    attempt(replace, model, 4, 4)
    ref_lora.replace_linear_with_lora(reference, 4, 4)
    assert sum(isinstance(m, LinearWithLoRA) for m in model.modules()) == 2 * 6 + 1, "wrap every nn.Linear"
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count == sum(p.numel() for p in reference.parameters() if p.requires_grad)
    idx = torch.randint(0, 100, (1, 5))
    assert torch.allclose(model(idx), original(idx), atol=1e-5), "B = 0: outputs must equal the original model"
