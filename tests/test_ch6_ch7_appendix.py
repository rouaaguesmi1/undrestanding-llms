"""Chapters 6-7 and appendices D-E: data preparation, collate function, LoRA, schedules."""
import math

import torch

from llm_from_scratch.classifier import SpamDataset, classify_review, prepare_spam_splits
from llm_from_scratch.instruct import custom_collate_fn, format_input, load_instruction_data, split_instruction_data
from llm_from_scratch.lora import LinearWithLoRA, replace_linear_with_lora
from llm_from_scratch.model import GPTModel, count_parameters, gpt2_config
from llm_from_scratch.train_extras import lr_at_step, train_model


def test_spam_data(tokenizer):
    paths = prepare_spam_splits()
    train = SpamDataset(paths["train"], tokenizer)
    val = SpamDataset(paths["validation"], tokenizer, max_length=train.max_length)
    test = SpamDataset(paths["test"], tokenizer, max_length=train.max_length)
    assert (len(train), len(val), len(test)) == (1045, 149, 300)
    assert train.max_length == 120
    x, y = train[0]
    assert x.shape == (120,) and y.item() in (0, 1)


def test_classify_review_handles_any_context():
    torch.manual_seed(123)
    cfg = gpt2_config(n_layers=1, context_length=32)
    model = GPTModel(cfg)
    model.out_head = torch.nn.Linear(cfg["emb_dim"], 2)
    import tiktoken
    assert classify_review("You are a winner!", model, tiktoken.get_encoding("gpt2"), "cpu", max_length=16) in ("spam", "not spam")


def test_instruction_data_and_prompt():
    data = load_instruction_data()
    train, val, test = split_instruction_data(data)
    assert (len(data), len(train), len(val), len(test)) == (1100, 935, 55, 110)
    prompt = format_input({"instruction": "Do X.", "input": ""})
    assert prompt.endswith("### Instruction:\nDo X.") and "### Input" not in prompt


def test_custom_collate_fn():
    inputs, targets = custom_collate_fn(([0, 1, 2, 3, 4], [5, 6], [7, 8, 9]))
    assert inputs.tolist() == [[0, 1, 2, 3, 4], [5, 6, 50256, 50256, 50256], [7, 8, 9, 50256, 50256]]
    assert targets.tolist() == [[1, 2, 3, 4, 50256], [6, 50256, -100, -100, -100], [8, 9, 50256, -100, -100]]


def test_ignore_index():
    logits = torch.tensor([[-1.0, 1.0], [-0.5, 1.5], [-0.5, 1.5]])
    ce = torch.nn.functional.cross_entropy
    assert round(ce(logits[:2], torch.tensor([0, 1])).item(), 4) == 1.1269
    assert round(ce(logits, torch.tensor([0, 1, 1])).item(), 4) == 0.7936
    assert round(ce(logits, torch.tensor([0, 1, -100])).item(), 4) == 1.1269


def test_lora_parameter_count_and_identity_at_start():
    cfg = gpt2_config()
    model = GPTModel(cfg)
    model.out_head = torch.nn.Linear(cfg["emb_dim"], 2)
    assert count_parameters(model) == 124_441_346
    for p in model.parameters():
        p.requires_grad = False
    replace_linear_with_lora(model, rank=16, alpha=16)
    assert count_parameters(model, trainable_only=True) == 2_666_528

    torch.manual_seed(0)
    linear = torch.nn.Linear(8, 4)
    x = torch.randn(3, 8)
    assert torch.equal(LinearWithLoRA(linear, rank=2, alpha=4)(x), linear(x))  # B = 0 at start


def test_learning_rate_schedule():
    total, warmup, peak = 135, 27, 0.01
    lrs = [lr_at_step(s, total, warmup, peak, initial_lr=1e-4, min_lr=1e-5) for s in range(total)]
    assert lrs[0] == 1e-4 and math.isclose(max(lrs), peak)
    assert all(a < b for a, b in zip(lrs[:warmup], lrs[1:warmup + 1]))            # rising
    assert all(a >= b for a, b in zip(lrs[warmup:], lrs[warmup + 1:]))            # falling
    assert abs(lrs[-1] - 1e-5) < 1e-5


def test_gradient_clipping_caps_the_norm():
    model = torch.nn.Linear(10, 10)
    (model(torch.randn(4, 10)) * 1000).sum().backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    norm = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters()))
    assert norm <= 1.0 + 1e-5


def test_clipping_starts_where_warmup_ends(monkeypatch, tokenizer):
    """Default: clip from the step where warmup ends. book_clipping=True: one step later, as printed."""

    def clipped_steps(book_clipping):
        calls = []
        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda params, max_norm: calls.append(max_norm))
        torch.manual_seed(123)
        model = GPTModel(gpt2_config(n_layers=1, n_heads=2, emb_dim=16, context_length=8))
        batches = [(torch.randint(0, 50257, (1, 8)), torch.randint(0, 50257, (1, 8))) for _ in range(4)]
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        train_model(model, batches, batches[:1], optimizer, "cpu", n_epochs=1, eval_freq=10, eval_iter=1,
                    start_context="Hi", tokenizer=tokenizer, warmup_steps=2, book_clipping=book_clipping)
        return len(calls)

    assert clipped_steps(book_clipping=False) == 2   # steps 2 and 3
    assert clipped_steps(book_clipping=True) == 1    # step 3 only
