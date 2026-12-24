import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm_from_scratch.model import GPT_CONFIG_124M, GPTModel  # noqa: E402


@pytest.fixture(scope="session")
def tokenizer():
    import tiktoken
    return tiktoken.get_encoding("gpt2")


@pytest.fixture(scope="session")
def verdict():
    from llm_from_scratch.data import load_the_verdict
    return load_the_verdict()


@pytest.fixture(scope="session")
def gpt_ch4():
    """Chapter 4: GPT_CONFIG_124M, seed 123, eval mode."""
    torch.manual_seed(123)
    return GPTModel(GPT_CONFIG_124M).eval()


@pytest.fixture(scope="session")
def gpt_ch5():
    """Chapter 5: same model with context_length=256, seed 123, eval mode."""
    torch.manual_seed(123)
    return GPTModel({**GPT_CONFIG_124M, "context_length": 256}).eval()
