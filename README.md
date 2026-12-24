# Understanding LLMs

**A study system for Sebastian Raschka's *Build a Large Language Model (From Scratch)* (Manning, 2025).** The
370-page book becomes:
- a summary of every chapter, told as one story, which the site also shows as one illustrated scroll with
  interactive figures;
- ten runnable notebooks;
- 45 diagrams, animations and result plots;
- an interactive study site;
- a spaced-repetition quiz and a search tool for the moments you are stuck;
- rebuild-from-memory drills;
- a paper that ties it all together.

This is an unofficial companion. It contains no text or figures from the book, so read it alongside your own
copy. Credits and licences are in [NOTICE.md](NOTICE.md).

![Road map: from text to a fine-tuned model in three stages](figures/roadmap.png)

## Pick your way in

| You have | Start with |
|---|---|
| 5 minutes | [The book on one page](docs/BOOK_IN_ONE_PAGE.md) |
| 10 minutes per chapter | the [chapter summaries](docs/summaries/): what each chapter does and why, section by section, with its figures, the numbers to remember, the usual mistakes and questions to check yourself. Online they form [one illustrated scroll](https://rouaaguesmi1.github.io/undrestanding-llms/book.html) with ten figures you can change |
| 20 minutes and a browser | the study site, online at <https://rouaaguesmi1.github.io/undrestanding-llms/>: change attention inputs, model sizes and sampling settings to watch the book's numbers move. Offline, open [`site/index.html`](site/index.html) from your own copy (GitHub shows the page's source, so download the file first with *Download raw file*) |
| an evening per chapter | the [notebooks](notebooks/), one per chapter, each with predictions to make before you run a cell |
| a question | `python study/search.py <words>` |
| 15 minutes a day | `python study/quiz.py`: spaced repetition over 184 cards |
| one evening | [the paper](docs/PAPER.md): the whole book as one pipeline, every experiment reproduced, nine errata |

## Quick start

```bash
git clone https://github.com/rouaaguesmi1/undrestanding-llms.git
cd undrestanding-llms
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt         # with an NVIDIA GPU, install PyTorch's CUDA build first (pytorch.org)
jupyter lab notebooks/
```

Python 3.10 or newer. Every notebook runs on a laptop CPU, and a GPU makes chapters 5–7 and the appendices
faster. The notebooks pick a GPU automatically. Expect slightly different numbers there: matching the book digit for
digit needs the CPU. On first use the notebooks download what they need:
- the SMS Spam Collection (chapter 6);
- the instruction dataset (chapter 7);
- OpenAI's GPT-2 weights (about 0.5 GB for the small model).

Weights go to `~/.cache/llm_from_scratch`, outside the repository; set `LLMFS_CACHE` to move them. To check
that everything runs in a few minutes instead of an hour, set `LLMFS_QUICK=1`, which shortens every training
run.

## Chapter map

| Book | Summary | Notebook | Diagrams and animations | Drill |
|---|---|---|---|---|
| Appendix A · PyTorch | [summary](docs/summaries/A-pytorch.md) | [00_pytorch_primer](notebooks/00_pytorch_primer.ipynb) | [graph](figures/appA_computation_graph.png), [training loop](figures/appA_training_loop.png) | |
| 1 · Understanding LLMs | [summary](docs/summaries/1-understanding-llms.md) | [01_understanding_llms](notebooks/01_understanding_llms.ipynb) | [AI hierarchy](figures/ch1_ai_hierarchy.png), [transformer family](figures/ch1_transformer_family.png), [GPT-3 data](figures/ch1_gpt3_data.png) | |
| 2 · Working with text | [summary](docs/summaries/2-working-with-text.md) | [02_working_with_text](notebooks/02_working_with_text.ipynb) | [pipeline](figures/ch2_text_pipeline.png), [sliding window](figures/ch2_sliding_window.gif), [BPE merges](figures/ch2_bpe_merges.gif), [embeddings](figures/ch2_embedding_lookup.png) | [drill](study/drills/drill_02_text.py) |
| 3 · Attention | [summary](docs/summaries/3-attention.md) | [03_attention](notebooks/03_attention.ipynb) | [Q, K, V recipe](figures/ch3_qkv_recipe.png), [heatmaps](figures/ch3_attention_heatmaps.png), [causal mask](figures/ch3_causal_mask.gif), [heads](figures/ch3_multihead_split.png) | [drill](study/drills/drill_03_attention.py) |
| 4 · The GPT model | [summary](docs/summaries/4-gpt-model.md) | [04_gpt_model](notebooks/04_gpt_model.ipynb) | [architecture](figures/gpt_architecture.png), [layer norm](figures/ch4_layernorm.png), [GELU](figures/ch4_gelu_relu.png), [shortcuts](figures/ch4_shortcut_gradients.png), [parameters](figures/ch4_param_breakdown.png), [generation](figures/ch4_generation.gif) | [drill](study/drills/drill_04_gpt.py) |
| 5 · Pretraining | [summary](docs/summaries/5-pretraining.md) | [05_pretraining](notebooks/05_pretraining.ipynb) | [loss](figures/ch5_loss_pipeline.png), [temperature](figures/ch5_temperature.gif), [top-k](figures/ch5_topk.png), [weight mapping](figures/ch5_weight_mapping.png), [our run](figures/result_ch5_pretraining_loss.png) | [drill](study/drills/drill_05_training.py) |
| 6 · Classification | [summary](docs/summaries/6-classification.md) | [06_finetune_classification](notebooks/06_finetune_classification.ipynb) | [classifier head](figures/ch6_classifier_head.png), [our run](figures/result_ch6_classifier.png) | [drill](study/drills/drill_06_classify.py) |
| 7 · Instructions | [summary](docs/summaries/7-instructions.md) | [07_finetune_instructions](notebooks/07_finetune_instructions.ipynb) | [prompt formats](figures/ch7_prompt_formats.png), [collate](figures/ch7_collate.png), [our run](figures/result_ch7_instruction_loss.png) | [drill](study/drills/drill_07_instruct.py) |
| Appendix D · Training loop | [summary](docs/summaries/D-training-loop.md) | [08_training_loop_extras](notebooks/08_training_loop_extras.ipynb) | [schedule](figures/appD_lr_schedule.png), [clipping](figures/appD_grad_clipping.png), [our run](figures/result_appD_training.png) | [drill](study/drills/drill_D_schedule.py) |
| Appendix E · LoRA | [summary](docs/summaries/E-lora.md) | [09_lora](notebooks/09_lora.ipynb) | [LoRA](figures/appE_lora.png), [our run](figures/result_appE_lora_loss.png) | [drill](study/drills/drill_E_lora.py) |

Chapters 2–7 and appendices A, D and E also have a "you are here" road map (`figures/roadmap_ch02.png` and so
on). The two remaining appendices are folded in:
- **Appendix B** (references) became [RESOURCES.md](docs/RESOURCES.md) and each notebook's "Go deeper" list.
- **Appendix C** (solutions) lives in the notebooks' exercise sections: each exercise is restated in a line,
  with the answer in a collapsible block.

One more summary goes past the book: [what changed after GPT-2](docs/summaries/X-beyond-gpt2.md), from RoPE and
grouped-query attention to mixtures of experts and reasoning models.

| Notebook | Training time on our laptop CPU | Book's time |
|---|---|---|
| 05 · Pretraining | 7.7 min | about 5 min (MacBook Air) |
| 06 · Classification | 19.1 min | 5.65 min (M3 MacBook Air) |
| 07 · Instructions, GPT-2 small | 19.9 min | 5.74 min (M3 MacBook Air CPU) |
| 08 · Appendix D | 9.3 min | about 5 min (MacBook Air) |
| 09 · LoRA | 41.6 min | 12.10 min (M3 MacBook Air) |

## Study tools

The method behind them is explained in [docs/STUDY_SYSTEM.md](docs/STUDY_SYSTEM.md): test yourself instead of
rereading, space the reviews out, mix the chapters, and rebuild the code from a blank page.

```bash
python study/quiz.py                         # today's cards: due ones first, then up to 10 new
python study/quiz.py --chapter 3 4           # only chapters 3 and 4  (1-7, A, D, E, X)
python study/quiz.py --stats                 # how far you are in each chapter

python study/search.py causal mask           # stuck? definitions, where to read, practice cards
python study/search.py --explain lora        # everything about one concept

pytest study/drills -k attention             # rebuild attention from memory; the tests judge it
```

- **Quiz:** 184 cards of six kinds: recall, numbers, why, predict-the-output, find-the-bug and put-in-order. The
  cards sit in Leitner boxes, so you see each one again after 1, 2, 4, 8 and then 16 days.
- **Search:** BM25 ranking, written from scratch, over 137 concepts, the notebooks, the docs and the code.
  Abbreviations are expanded and typos get a "did you mean".
- **Drills:** eight skeleton files with the bodies removed (see [study/drills/README.md](study/drills/README.md)).
- **Anki:** import [`study/flashcards.csv`](study/flashcards.csv) if you prefer your phone.
- **Site:** [`site/index.html`](site/index.html) runs offline in any browser. It combines:
  - live explorers for next-token sampling, attention, model sizes, tokenization, training curves and LoRA;
  - the same quiz in the browser;
  - a look-up with an A–Z glossary.
- **Scroll:** [`site/book.html`](site/book.html) puts the eleven summaries on one page, with a contents bar, a
  quiz button and a notebook link for each chapter, and ten interactive figures built on the book's own examples,
  from one neuron's gradients to gradient clipping. Open it from a clone to see the figures offline.

## What the reproduction found

Nearly every experiment the book runs on a laptop reproduces **exactly** on a Windows laptop CPU with the book's
seeds:
- the toy network's first logits;
- the context vectors;
- the 163,009,536 parameters;
- the pretraining log at every printed step;
- the sampling counts;
- the spam classifier's 97.21% / 97.32% / 95.67% accuracies;
- appendix D's training log, once the book's original clipping step is restored (`book_clipping=True`).

The exception is appendix E's LoRA run. It is identical to the book's for its first 150 steps, then drifts slowly
through rounding and ends at 96.00% test accuracy against the book's 98.00%.

The [paper](docs/PAPER.md) has the full comparison table, explains why exact reproduction depends on the order of
random draws, lists nine errata with fixes, and covers what changed in LLMs after GPT-2.

## Documents

| Document | What it is |
|---|---|
| [summaries/](docs/summaries/) | each chapter as one story: section by section, with figures, numbers to remember, pitfalls and questions |
| [PAPER.md](docs/PAPER.md) | the study paper: pipeline, parameter derivation, reproduction, errata, what came after GPT-2 |
| [BOOK_IN_ONE_PAGE.md](docs/BOOK_IN_ONE_PAGE.md) | each chapter as one sentence, three things to remember, one number and one line of code |
| [SHAPES.md](docs/SHAPES.md) | every tensor shape through GPT-2 small, the first thing to check when code breaks |
| [DIAGRAMS.md](docs/DIAGRAMS.md) | ten Mermaid diagrams that render on GitHub |
| [GLOSSARY.md](docs/GLOSSARY.md) | 137 terms, A to Z, generated from the knowledge base |
| [STUDY_SYSTEM.md](docs/STUDY_SYSTEM.md) | how to learn the book: the daily routine and the research behind it |
| [RESOURCES.md](docs/RESOURCES.md) | checked videos, interactive tools, articles and mini-projects, chapter by chapter |

## Rebuilding

```bash
python scripts/build_notebooks.py                     # notebooks/src/*.py → notebooks/*.ipynb, without outputs
python scripts/build_notebooks.py --execute           # build and run all (about an hour on a CPU)
python scripts/build_notebooks.py --execute --only 05 # one notebook
python scripts/build_notebooks.py --execute --quick   # smoke run with short trainings
python scripts/make_figures.py                        # every diagram and animation in figures/
python scripts/build_study_assets.py                  # glossary, flashcards.csv, site/index.html, site/kb.json, site/book.html
python scripts/summaries.py                           # check the chapter summaries without building
pytest                                                # the book's numbers as tests
DRILLS_REFERENCE=1 pytest study/drills                # check the drill tests against the reference code
```

Edit the notebook sources in `notebooks/src/`, not the `.ipynb` files. Edit the knowledge base in `study/kb.py`,
the site in `site/template.html`, and the summaries in `docs/summaries/` (the scroll's layout and figures are in
`site/book_template.html`), then rerun `build_study_assets.py`.

## Layout

```
llm_from_scratch/   the book's code as one package: tokenizers, attention, GPT model, training, fine-tuning, LoRA
notebooks/          00–09, executed (sources in notebooks/src/)
figures/            diagrams, animations and plots of our training runs
docs/               chapter summaries, paper, one-page summary, shapes, diagrams, glossary, study method, resources
study/              quiz.py, search.py, kb.py (the knowledge base), flashcards.csv, drills/
site/               the study site and the scroll (sources: template.html and book_template.html)
tests/              pytest suite
scripts/            builders for notebooks, figures, study assets and the scroll
data/               the-verdict.txt (public domain); downloaded datasets land here and are git-ignored
licenses/           the licence of the book's code, which llm_from_scratch/ adapts
.github/workflows/  publishes the site and its figures to GitHub Pages
```

## Credits

The code follows [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (Apache-2.0, © Sebastian
Raschka) with the changes listed in [NOTICE.md](NOTICE.md). The summaries, diagrams, notebook text and study tools are
our own. Buy the book: it is far better than any summary.

This repository is licensed under the Apache License 2.0: see [LICENSE](LICENSE).
