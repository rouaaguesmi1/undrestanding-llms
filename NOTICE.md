# Notice and credits

This repository is an **unofficial study companion** to *Build a Large Language Model (From Scratch)* by
Sebastian Raschka (Manning Publications, ©2025, ISBN 9781633437166). It is not affiliated with, reviewed by
or endorsed by the author or the publisher. Buy the book: it is the source of everything here.

## Licence

This repository is licensed under the Apache License 2.0 ([LICENSE](LICENSE)), Copyright 2026 Rouaa Guesmi.
The code adapted from the book's repository keeps its original copyright notice (see *Code* below). Neither
licence covers the book itself.

## The book

- No text, figures or listings from the book are reproduced. The summaries, notebooks, figures, flashcards
  and glossary are written in our own words and drawn by our own scripts.
- Numbers quoted from the book (losses, accuracies, parameter counts, timings) appear as facts to check a
  reproduction against, with the book's section named.
- The book's PDF must never be committed. `.gitignore` excludes `*.pdf` and `book/`.

## Code

The package in `llm_from_scratch/` follows the structure and the algorithms of the book's official code,
published by Sebastian Raschka at <https://github.com/rasbt/LLMs-from-scratch> under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) (Copyright 2023-2026 Sebastian Raschka).
That licence adds one exclusion to the standard Apache text: the books and the images related to the code are
not covered. A copy is in [licenses/LLMs-from-scratch-LICENSE.txt](licenses/LLMs-from-scratch-LICENSE.txt),
and each adapted module in `llm_from_scratch/` says so in its first two lines. What changed here:

- the chapter code is reorganised into an importable package with type hints and docstrings;
- the errata listed in `docs/PAPER.md` are fixed in code, each with a comment;
- helpers were added: plotting, dataset preparation, a weight loader that reads Hugging Face's
  `safetensors` file instead of TensorFlow checkpoints, and the learning-rate schedule as a function.

Everything else (`notebooks/`, `study/`, `scripts/`, `site/`, `tests/`, `docs/`) was written for this
repository. The notebooks and the drills build the same algorithms step by step, so their code follows the
book's code too.

## Data and weights

| What | Source | Terms |
|---|---|---|
| *The Verdict*, Edith Wharton (1908) | the book's repository | public domain |
| SMS Spam Collection (Almeida and Gómez Hidalgo, 2011) | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | CC BY 4.0 |
| 1,100 instruction–response pairs | the book's repository (`ch07/01_main-chapter-code/instruction-data.json`) | as published there |
| GPT-2 weights (OpenAI, 2019) | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) and siblings on Hugging Face | MIT |

Datasets other than *The Verdict* and all model weights are downloaded at run time into
`~/.cache/llm_from_scratch` or `data/` and are git-ignored.

## Links

Videos, articles, papers and tools linked from `docs/RESOURCES.md` and the study site belong to their
authors. Links were checked in December 2026.
