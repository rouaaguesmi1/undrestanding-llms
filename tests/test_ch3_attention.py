"""Chapter 3: every attention variant reproduces the book's printed outputs."""
import torch

from llm_from_scratch.attention import (EXAMPLE_INPUTS, CausalAttention, MultiHeadAttention,
                                        MultiHeadAttentionWrapper, SelfAttention_v1, SelfAttention_v2,
                                        simple_attention)

X = EXAMPLE_INPUTS
BATCH = torch.stack((X, X), dim=0)  # (2, 6, 3)


def close(a, b):
    return torch.allclose(a, torch.tensor(b), atol=1e-4)


def test_simple_attention():
    context, weights = simple_attention(X)
    assert close((X @ X.T)[1], [0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865])
    assert close(weights[1], [0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581])
    assert close(context[1], [0.4419, 0.6515, 0.5683])
    assert torch.allclose(weights.sum(dim=-1), torch.ones(6))


def test_self_attention_v1_v2():
    torch.manual_seed(123)
    assert close(SelfAttention_v1(3, 2)(X)[0], [0.2996, 0.8053])
    torch.manual_seed(789)
    assert close(SelfAttention_v2(3, 2)(X)[0], [-0.0739, 0.0713])


def test_causal_and_wrapper():
    torch.manual_seed(123)
    out = CausalAttention(3, 2, context_length=6, dropout=0.0)(BATCH)
    assert out.shape == (2, 6, 2) and close(out[0, 0], [-0.4519, 0.2216])
    torch.manual_seed(123)
    out = MultiHeadAttentionWrapper(3, 2, 6, 0.0, num_heads=2)(BATCH)
    assert out.shape == (2, 6, 4) and close(out[0, 0], [-0.4519, 0.2216, 0.4772, 0.1063])


def test_multihead_attention():
    torch.manual_seed(123)
    mha = MultiHeadAttention(3, 2, 6, 0.0, num_heads=2)
    out = mha(BATCH)
    assert out.shape == (2, 6, 2) and close(out[0, 0], [0.3190, 0.4858])


def test_causality_future_tokens_do_not_matter():
    torch.manual_seed(0)
    mha = MultiHeadAttention(3, 4, 6, 0.0, num_heads=2).eval()
    changed = BATCH.clone()
    changed[:, 4:] = torch.randn(2, 2, 3)  # change only the last two tokens
    assert torch.allclose(mha(BATCH)[:, :4], mha(changed)[:, :4], atol=1e-6)


def test_matches_pytorch_scaled_dot_product_attention():
    torch.manual_seed(0)
    mha = MultiHeadAttention(3, 4, 6, 0.0, num_heads=2).eval()
    b, n = BATCH.shape[:2]
    split = lambda t: t.view(b, n, 2, 2).transpose(1, 2)  # noqa: E731
    q, k, v = split(mha.W_query(BATCH)), split(mha.W_key(BATCH)), split(mha.W_value(BATCH))
    ctx = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = mha.out_proj(ctx.transpose(1, 2).reshape(b, n, 4))
    assert torch.allclose(mha(BATCH), ref, atol=1e-6)
