"""Drill 06 · Turn a GPT into a classifier (chapter 6). Rebuild from memory, then run:

    pytest study/drills -k classify -v
"""
import torch


def add_classification_head(model, num_classes: int = 2):
    """Prepare a pretrained GPTModel for classification fine-tuning, in place, and return it.

    1. freeze every parameter
    2. replace model.out_head with nn.Linear(emb_dim, num_classes) (new layers are trainable)
    3. make the LAST transformer block and the final LayerNorm trainable again
    """
    raise NotImplementedError("drill_06: add_classification_head")


def classify(model, token_ids: list, max_length: int, pad_token_id: int = 50256) -> int:
    """Predict the class of one tokenized text.

    Let L = min(max_length, the model's context length). Truncate to L tokens, pad with pad_token_id up to L,
    add a batch dimension, run the model without gradients (eval mode) and return the argmax of the LAST
    position's logits as an int.
    """
    raise NotImplementedError("drill_06: classify")
