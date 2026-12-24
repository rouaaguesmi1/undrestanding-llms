"""llm_from_scratch - the code of Sebastian Raschka's *Build a Large Language Model (From Scratch)*,
reorganized as one importable package (one module per chapter), with comments and fixes.

    chapter 2   tokenizers.py, data.py        text -> token IDs -> (input, target) batches
    chapter 3   attention.py                  self-attention -> causal -> multi-head
    chapter 4   model.py, generation.py       GPTModel, generate_text_simple
    chapter 5   train.py, generation.py,      loss, training loop, temperature/top-k,
                gpt2_weights.py               loading OpenAI's GPT-2 weights
    chapter 6   classifier.py                 spam classifier fine-tuning
    chapter 7   instruct.py                   instruction fine-tuning + LLM-as-judge
    appendix D  train_extras.py               warmup, cosine decay, gradient clipping
    appendix E  lora.py                       LoRA

Class and function names follow the book (``MultiHeadAttention``, ``train_model_simple``...) so
you can search for a name in the book and find it here, and the reverse.

Adapted from https://github.com/rasbt/LLMs-from-scratch (Apache License 2.0,
Copyright 2023-2026 Sebastian Raschka). See NOTICE.md.
"""
__version__ = "1.0.0"
