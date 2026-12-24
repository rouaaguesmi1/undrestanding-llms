"""Drill 07 · Instruction data (chapter 7). Rebuild from memory, then run:

    pytest study/drills -k instruct -v
"""
import torch


def format_input(entry: dict) -> str:
    """Alpaca-style prompt for {"instruction", "input", "output"}, WITHOUT the response.

    "Below is an instruction that describes a task. Write a response that appropriately completes the request."
    then a blank line, "### Instruction:", a newline and the instruction; if entry["input"] is not empty, a blank
    line, "### Input:", a newline and the input.
    """
    raise NotImplementedError("drill_07: format_input")


def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=None, device="cpu"):
    """batch: list of token-ID lists. Return (inputs, targets), both (b, L) long tensors on device.

    Append one pad token to each item, pad all items to the same length (the longest item + 1), inputs = all
    but the last token, targets = all but the first. In each target row, replace every pad token except the
    first by ignore_index. Finally truncate to allowed_max_length if given.
    """
    raise NotImplementedError("drill_07: custom_collate_fn")
