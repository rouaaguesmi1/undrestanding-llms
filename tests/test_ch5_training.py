"""Chapter 5: loss, perplexity, decoding strategies and GPT-2 weight loading."""
import pytest
import torch

from llm_from_scratch.data import create_dataloader_v1
from llm_from_scratch.generation import TOY_LOGITS, generate, text_to_token_ids, token_ids_to_text, top_k_filter
from llm_from_scratch.gpt2_weights import gpt2_weights_path
from llm_from_scratch.train import calc_loss_loader

INPUTS = torch.tensor([[16833, 3626, 6100], [40, 1107, 588]])      # "every effort moves" / "I really like"
TARGETS = torch.tensor([[3626, 6100, 345], [1107, 588, 11311]])    # " effort moves you" / " really like chocolate"


def test_cross_entropy_and_perplexity(gpt_ch5):
    with torch.no_grad():
        logits = gpt_ch5(INPUTS)
    probas = torch.softmax(logits, dim=-1)
    assert torch.allclose(probas[0, [0, 1, 2], TARGETS[0]], torch.tensor([7.4541e-05, 3.1061e-05, 1.1563e-05]), rtol=1e-3)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), TARGETS.flatten())
    assert abs(loss.item() - 10.7940) < 1e-3
    assert abs(torch.exp(loss).item() - 48725.8203) < 5


def test_initial_loader_loss(gpt_ch5, verdict):
    split = int(0.9 * len(verdict))
    torch.manual_seed(123)
    train_loader = create_dataloader_v1(verdict[:split], batch_size=2, max_length=256, stride=256,
                                        drop_last=True, shuffle=True)
    val_loader = create_dataloader_v1(verdict[split:], batch_size=2, max_length=256, stride=256,
                                      drop_last=False, shuffle=False)
    assert (len(train_loader), len(val_loader)) == (9, 1)
    with torch.no_grad():
        assert abs(calc_loss_loader(train_loader, gpt_ch5, "cpu") - 10.98758347829183) < 1e-3
        assert abs(calc_loss_loader(val_loader, gpt_ch5, "cpu") - 10.98110580444336) < 1e-3


def test_temperature_and_top_k():
    filtered = top_k_filter(TOY_LOGITS, 3)
    probs = torch.softmax(filtered, dim=-1)
    expected = torch.tensor([0.0615, 0, 0, 0.5775, 0, 0, 0, 0.3610, 0])
    assert torch.allclose(probs, expected, atol=1e-4)
    batch = torch.stack([TOY_LOGITS, TOY_LOGITS.flip(0)])  # batch of 2: the book's version breaks here
    assert (top_k_filter(batch, 3) > float("-inf")).sum(dim=-1).tolist() == [3, 3]
    flat = torch.softmax(TOY_LOGITS / 5, -1)
    sharp = torch.softmax(TOY_LOGITS / 0.1, -1)
    assert flat.max() < torch.softmax(TOY_LOGITS, -1).max() < sharp.max()


@pytest.mark.skipif(not gpt2_weights_path().exists(), reason="GPT-2 weights not downloaded yet")
def test_pretrained_gpt2_generation(tokenizer):
    from llm_from_scratch.gpt2_weights import load_pretrained_gpt2

    gpt = load_pretrained_gpt2(device="cpu")
    torch.manual_seed(123)
    ids = generate(gpt, text_to_token_ids("Every effort moves you", tokenizer), max_new_tokens=25,
                   context_size=1024, top_k=50, temperature=1.5)
    text = token_ids_to_text(ids, tokenizer)
    assert text.startswith("Every effort moves you toward finding an ideal new way to practice something!")
