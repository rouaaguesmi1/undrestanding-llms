# Adapted from Sebastian Raschka's LLMs-from-scratch (https://github.com/rasbt/LLMs-from-scratch),
# Apache License 2.0, Copyright 2023-2026 Sebastian Raschka. Changed here: see NOTICE.md.
"""Chapter 5.5 - loading OpenAI's pretrained GPT-2 weights into our own GPTModel.

The book downloads OpenAI's original TensorFlow checkpoint (needs TensorFlow installed).
This module downloads the same weights from Hugging Face in the ``safetensors`` format instead:
no TensorFlow, one file, and the mapping onto our layers is the same idea.

Two details matter when copying the weights:
1. OpenAI stores the Q, K and V projections as ONE matrix ``c_attn`` (768 x 2304): split it in 3.
2. OpenAI's "Conv1D" layers store weights as (in, out); ``nn.Linear`` stores (out, in): transpose.
"""
from __future__ import annotations

import torch

from .model import GPTModel, gpt2_config
from .paths import CACHE_DIR, download_file, get_device

HF_REPOS = {
    "gpt2-small (124M)": "openai-community/gpt2",
    "gpt2-medium (355M)": "openai-community/gpt2-medium",
    "gpt2-large (774M)": "openai-community/gpt2-large",
    "gpt2-xl (1558M)": "openai-community/gpt2-xl",
}


def gpt2_weights_path(model_name: str = "gpt2-small (124M)"):
    size = model_name.split("(")[-1].rstrip(")")  # "124M"
    return CACHE_DIR / "gpt2" / size / "model.safetensors"


def download_gpt2_weights(model_name: str = "gpt2-small (124M)"):
    """Download once to ~/.cache/llm_from_scratch (outside the repo). small: 548 MB, medium: 1.5 GB."""
    path = gpt2_weights_path(model_name)
    url = f"https://huggingface.co/{HF_REPOS[model_name]}/resolve/main/model.safetensors"
    download_file(url, path)
    return path


def load_gpt2_state(model_name: str = "gpt2-small (124M)") -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    state = load_file(str(download_gpt2_weights(model_name)))
    return {k.removeprefix("transformer."): v for k, v in state.items()}


def assign(left: torch.Tensor, right: torch.Tensor) -> torch.nn.Parameter:
    """Return ``right`` as a new Parameter after checking it has the shape of ``left``."""
    if left is None:
        raise ValueError("This layer has no bias. OpenAI's GPT-2 uses query/key/value biases: build the model "
                         "with qkv_bias=True (see gpt2_config).")
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {tuple(left.shape)}, Right: {tuple(right.shape)}")
    return torch.nn.Parameter(right.detach().clone().contiguous())


def load_weights_into_gpt(gpt: GPTModel, params: dict[str, torch.Tensor]) -> None:
    """Copy Hugging Face GPT-2 tensors into our GPTModel (needs ``qkv_bias=True``)."""
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe.weight"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte.weight"])

    for b, block in enumerate(gpt.trf_blocks):
        p = f"h.{b}."
        q_w, k_w, v_w = torch.chunk(params[p + "attn.c_attn.weight"], 3, dim=-1)
        block.att.W_query.weight = assign(block.att.W_query.weight, q_w.T)
        block.att.W_key.weight = assign(block.att.W_key.weight, k_w.T)
        block.att.W_value.weight = assign(block.att.W_value.weight, v_w.T)

        q_b, k_b, v_b = torch.chunk(params[p + "attn.c_attn.bias"], 3, dim=-1)
        block.att.W_query.bias = assign(block.att.W_query.bias, q_b)
        block.att.W_key.bias = assign(block.att.W_key.bias, k_b)
        block.att.W_value.bias = assign(block.att.W_value.bias, v_b)

        block.att.out_proj.weight = assign(block.att.out_proj.weight, params[p + "attn.c_proj.weight"].T)
        block.att.out_proj.bias = assign(block.att.out_proj.bias, params[p + "attn.c_proj.bias"])

        block.ff.layers[0].weight = assign(block.ff.layers[0].weight, params[p + "mlp.c_fc.weight"].T)
        block.ff.layers[0].bias = assign(block.ff.layers[0].bias, params[p + "mlp.c_fc.bias"])
        block.ff.layers[2].weight = assign(block.ff.layers[2].weight, params[p + "mlp.c_proj.weight"].T)
        block.ff.layers[2].bias = assign(block.ff.layers[2].bias, params[p + "mlp.c_proj.bias"])

        block.norm1.scale = assign(block.norm1.scale, params[p + "ln_1.weight"])
        block.norm1.shift = assign(block.norm1.shift, params[p + "ln_1.bias"])
        block.norm2.scale = assign(block.norm2.scale, params[p + "ln_2.weight"])
        block.norm2.shift = assign(block.norm2.shift, params[p + "ln_2.bias"])
        # params[p + "attn.bias"] is GPT-2's stored causal mask, not a weight: we build our own.

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["ln_f.weight"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["ln_f.bias"])
    # Weight tying: GPT-2 has no separate output matrix, it reuses the token embedding.
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte.weight"])


def load_pretrained_gpt2(model_name: str = "gpt2-small (124M)", device=None, **cfg_overrides) -> GPTModel:
    """Build a GPTModel of the right size, fill it with OpenAI's weights, return it in eval mode."""
    cfg = gpt2_config(model_name, **cfg_overrides)
    model = GPTModel(cfg)
    load_weights_into_gpt(model, load_gpt2_state(model_name))
    model.cfg = cfg
    return model.to(device or get_device()).eval()
