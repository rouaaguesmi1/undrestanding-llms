# Chapter summaries

Each stop of *Build a Large Language Model (From Scratch)* told as one story, in plain words. Each summary covers:
- what the chapter does, section by section, and how each step leads to the next;
- the figures that explain it;
- the numbers worth remembering;
- the usual mistakes;
- a few questions to test yourself.

The same summaries are on the study site as **one long illustrated scroll**, with interactive figures:
<https://rouaaguesmi1.github.io/undrestanding-llms/book.html>. Each notebook links back to its summary from the table at its top.

| Stop | Summary | Notebook | In one sentence |
|---|---|---|---|
| Appendix A | [Introduction to PyTorch](A-pytorch.md) | [00_pytorch_primer](../../notebooks/00_pytorch_primer.ipynb) | Tensors, automatic gradients and building blocks, combined into the training loop every chapter reuses. |
| Chapter 1 | [Understanding large language models](1-understanding-llms.md) | [01_understanding_llms](../../notebooks/01_understanding_llms.ipynb) | A huge network trained to predict the next word, then fine-tuned for a task, and the plan for building one. |
| Chapter 2 | [Working with text data](2-working-with-text.md) | [02_working_with_text](../../notebooks/02_working_with_text.ipynb) | Text becomes tokens, token IDs, training windows shifted by one, and finally vectors. |
| Chapter 3 | [Coding attention mechanisms](3-attention.md) | [03_attention](../../notebooks/03_attention.ipynb) | Every token builds a new vector as a weighted mix of all tokens; four versions, ending with multi-head causal attention. |
| Chapter 4 | [Implementing a GPT model](4-gpt-model.md) | [04_gpt_model](../../notebooks/04_gpt_model.ipynb) | Attention, feed-forward networks, normalization and shortcuts stacked into GPT-2, which generates (untrained) text. |
| Chapter 5 | [Pretraining on unlabeled data](5-pretraining.md) | [05_pretraining](../../notebooks/05_pretraining.ipynb) | Loss, training loop, temperature and top-k, saving weights, and loading OpenAI's GPT-2. |
| Chapter 6 | [Fine-tuning for classification](6-classification.md) | [06_finetune_classification](../../notebooks/06_finetune_classification.ipynb) | GPT-2 becomes a spam detector by swapping its output layer and reading the last token. |
| Chapter 7 | [Fine-tuning to follow instructions](7-instructions.md) | [07_finetune_instructions](../../notebooks/07_finetune_instructions.ipynb) | GPT-2 becomes a small assistant: prompt templates, padding and masking, two epochs, and an LLM judge. |
| Appendix D | [Bells and whistles for the training loop](D-training-loop.md) | [08_training_loop_extras](../../notebooks/08_training_loop_extras.ipynb) | Warmup, cosine decay and gradient clipping make training more stable. |
| Appendix E | [Parameter-efficient fine-tuning with LoRA](E-lora.md) | [09_lora](../../notebooks/09_lora.ipynb) | Freeze the model and train small low-rank add-ons: 2% of the weights, similar accuracy. |
| Beyond the book | [What changed after GPT-2](X-beyond-gpt2.md) | | The same skeleton with modern parts: RoPE, RMSNorm, SwiGLU, grouped-query attention, experts, reasoning. |

**How to use them**
- **Before a notebook:** read the summary to know where the chapter is going.
- **After a notebook:** read it again to connect what you ran.
- **For revision:** answer the "Check yourself" questions, then drill the flashcards with `python study/quiz.py`.

Appendix B (references) and appendix C (exercise solutions) are lists rather than chapters, so they have no summary. Their
material is folded into [RESOURCES.md](../RESOURCES.md) and the notebooks' exercises.

These summaries are written in our own words and contain no text from the book. Read them alongside your own copy.
