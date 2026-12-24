# Notebooks

One notebook per chapter of *Build a Large Language Model (From Scratch)*. Each one is stored **executed**, so you can
read the outputs on GitHub without running anything. To run one yourself, see the
[quick start](../README.md#quick-start), then `jupyter lab notebooks/`.

Each notebook's top table links to its [chapter summary](../docs/summaries/), which tells the whole chapter as one
story. Read the summary before the notebook to know where it is going, and again after it to connect what you ran.

| # | Notebook | Book | You build | Study | Training on a laptop CPU |
|---|---|---|---|---|---|
| 00 | [PyTorch in one sitting](00_pytorch_primer.ipynb) | App. A | tensors, autograd, a training loop, a 2,213-parameter network | 40 min | seconds |
| 01 | [Understanding LLMs](01_understanding_llms.ipynb) | Ch. 1 | the vocabulary of the field, and a first look at GPT-2 through tiktoken | 30 min | none |
| 02 | [Working with text](02_working_with_text.ipynb) | Ch. 2 | two tokenizers, BPE, the sliding-window dataset, embeddings | 60 min | none |
| 03 | [Attention](03_attention.ipynb) | Ch. 3 | self-attention in four versions, up to multi-head attention | 90 min | none |
| 04 | [The GPT model](04_gpt_model.ipynb) | Ch. 4 | layer norm, GELU, shortcuts, the transformer block, GPT-2 small | 75 min | under a minute |
| 05 | [Pretraining](05_pretraining.ipynb) | Ch. 5 | the loss, the training loop, temperature and top-k, OpenAI's weights | 90 min | 7.7 min |
| 06 | [Classification](06_finetune_classification.ipynb) | Ch. 6 | a spam classifier from GPT-2 | 60 min | 19.1 min |
| 07 | [Instructions](07_finetune_instructions.ipynb) | Ch. 7 | an instruction-following assistant, and its evaluation | 75 min | 19.9 min (GPT-2 small) |
| 08 | [Training-loop extras](08_training_loop_extras.ipynb) | App. D | warmup, cosine decay, gradient clipping | 40 min | 9.3 min |
| 09 | [LoRA](09_lora.ipynb) | App. E | low-rank adapters, then the spam classifier again with 2.1% of the weights | 45 min | 41.6 min |

Training times were measured on a Windows laptop CPU, which is roughly three times slower than the M3 MacBook Air in
the book's timings. For chapters 6 and 7 and appendix E, the book reports under a minute on data-center GPUs such as
the A100.

## How the notebooks are laid out

All follow the same pattern; 01, the overview chapter, has no code to debug and no exercises.

1. **TL;DR and the idea in plain words.** Read these first, then the book's chapter.
2. **The code, step by step.** It imports the finished pieces from [`llm_from_scratch/`](../llm_from_scratch), so
   each notebook starts clean and shows only what is new in its chapter.
3. **🔮 Predict.** Write your guess down before you run the next cell; a wrong guess teaches more than reading the
   answer.
4. **🐛 Bug zoo.** Common mistakes, run on purpose, so you recognise the symptoms later.
5. **🏋️ Exercises.** The book's exercises in a line each, with collapsible answers.
6. **🧠 Self-test.** Questions to answer out loud before clicking.
7. **🔗 Connect the dots** and **📚 Go deeper.** Links to the other chapters, the free video course and bonus
   material.

## Settings

| Environment variable | Effect |
|---|---|
| `LLMFS_QUICK=1` | short training runs: check that everything works in minutes |
| `LLMFS_CH7_MODEL` | chapter 7's model; the default is `gpt2-small (124M)`, and the book uses `gpt2-medium (355M)` |
| `LLMFS_DEVICE` | force `cpu`, `cuda` or `mps` |
| `LLMFS_CACHE` | where the GPT-2 weights and checkpoints go (default `~/.cache/llm_from_scratch`) |
| `LLMFS_DATA` | where datasets go (default `data/`) |

Chapter 7 can grade the model's answers with Llama 3 as a judge, as the book does. That step needs
[Ollama](https://ollama.com) running with `ollama pull llama3`; without it the notebook skips that step. A simple
word-overlap score between the model's answers and the reference answers is always reported.

## Editing

The notebooks are generated. Change the sources in [`src/`](src) (plain Python files in the "percent" format), then
rebuild:

```bash
python scripts/build_notebooks.py --execute --only 03    # rebuild and run notebook 03
```
