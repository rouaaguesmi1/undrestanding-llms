"""Chapter 4: architecture, parameter counts and untrained generation match the book."""
import torch

from llm_from_scratch.attention import MultiHeadAttention
from llm_from_scratch.generation import generate_text_simple
from llm_from_scratch.model import (GELU, GPT_CONFIG_124M, ExampleDeepNeuralNetwork, FeedForward, LayerNorm,
                                    TransformerBlock, count_parameters, gradient_means, model_memory_mb,
                                    param_breakdown)


def test_parameter_counts(gpt_ch4):
    assert count_parameters(gpt_ch4) == 163_009_536
    assert count_parameters(gpt_ch4) - gpt_ch4.out_head.weight.numel() == 124_412_160
    assert round(model_memory_mb(gpt_ch4), 2) == 621.83
    parts = param_breakdown(GPT_CONFIG_124M)
    assert parts["total"] == 163_009_536 and parts["total_weight_tied"] == 124_412_160
    assert parts["feedforward_per_block"] == count_parameters(FeedForward(GPT_CONFIG_124M)) == 4_722_432
    block = TransformerBlock(GPT_CONFIG_124M)
    assert parts["attention_per_block"] == count_parameters(block.att) == 2_360_064
    assert parts["per_block"] == count_parameters(block)


def test_breakdown_formula_with_qkv_bias():
    cfg = {**GPT_CONFIG_124M, "qkv_bias": True, "n_layers": 2, "vocab_size": 1000}
    from llm_from_scratch.model import GPTModel
    assert param_breakdown(cfg)["total"] == count_parameters(GPTModel(cfg))


def test_layernorm_and_gelu():
    torch.manual_seed(123)
    x = torch.randn(2, 5)
    out = LayerNorm(5)(x)
    assert torch.allclose(out.mean(-1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(out.var(-1, unbiased=False), torch.ones(2), atol=1e-4)
    t = torch.linspace(-3, 3, 50)
    assert torch.allclose(GELU()(t), torch.nn.functional.gelu(t, approximate="tanh"), atol=1e-6)


def test_shortcut_gradients():
    sizes, x = [3, 3, 3, 3, 3, 1], torch.tensor([[1.0, 0.0, -1.0]])
    torch.manual_seed(123)
    without = gradient_means(ExampleDeepNeuralNetwork(sizes, use_shortcut=False), x)
    torch.manual_seed(123)
    with_sc = gradient_means(ExampleDeepNeuralNetwork(sizes, use_shortcut=True), x)
    assert abs(without["layers.0.0.weight"] - 0.000201735) < 1e-7
    assert abs(with_sc["layers.0.0.weight"] - 0.2216979265) < 1e-6
    assert abs(with_sc["layers.4.0.weight"] - 1.3258541822) < 1e-6


def test_transformer_block_keeps_shape():
    torch.manual_seed(123)
    x = torch.rand(2, 4, 768)
    assert TransformerBlock(GPT_CONFIG_124M)(x).shape == x.shape
    assert MultiHeadAttention(768, 768, 1024, 0.0, 12)(x).shape == x.shape


def test_untrained_generation(gpt_ch4, tokenizer):
    encoded = torch.tensor(tokenizer.encode("Hello, I am")).unsqueeze(0)
    assert encoded.tolist() == [[15496, 11, 314, 716]]
    out = generate_text_simple(gpt_ch4, encoded, max_new_tokens=6, context_size=1024)
    assert out.shape == (1, 10)
    assert tokenizer.decode(out[0].tolist()) == "Hello, I am Featureiman Byeswickattribute argue"
