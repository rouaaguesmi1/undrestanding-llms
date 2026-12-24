# Resources: what to watch, play with, read and build

Hand-picked and checked (December 2026). Organized by chapter first, then by type. ★ = start here.

## The official companions

- ★ [Book code repository: rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch): the
  author's notebooks, exercise solutions and a large collection of bonus material (listed per chapter below).
- ★ [Book companion hub](https://sebastianraschka.com/llms-from-scratch/) and the free
  [code-along video course on YouTube](https://www.youtube.com/playlist?list=PLTKMiZHVd_2IIEsoJrWACkIxLRdfMlw11)
  by the author, chapter by chapter.
- [*Master and Build Large Language Models*](https://www.manning.com/livevideo/master-and-build-large-language-models):
  a separate, paid 17-hour video course from Manning.
- [Ahead of AI](https://magazine.sebastianraschka.com/), the author's magazine: long, from-scratch articles
  on new LLM techniques.
- Next book: [*Build a Reasoning Model (From Scratch)*](https://github.com/rasbt/reasoning-from-scratch).

## By chapter

| Chapter | Watch | Play | Read | Build next |
|---|---|---|---|---|
| A · PyTorch | | | [PyTorch "Learn the Basics"](https://pytorch.org/tutorials/beginner/basics/intro.html); Raschka's free [Deep Learning Fundamentals](https://lightning.ai/courses/deep-learning-fundamentals/) course | Karpathy's [micrograd](https://github.com/karpathy/micrograd) (autograd in 100 lines) |
| 1 · LLMs | Karpathy, [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI); 3Blue1Brown, [Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M) | | [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) | Karpathy's [makemore](https://github.com/karpathy/makemore) (character-level models, bigram first) |
| 2 · Text | ★ Karpathy, [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) | ★ [tiktokenizer](https://tiktokenizer.vercel.app/): see any text split into tokens | Raschka, [BPE from scratch](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html) | [minbpe](https://github.com/karpathy/minbpe); repo bonus [05_bpe-from-scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02/05_bpe-from-scratch), [04_bonus_dataloader-intuition](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02/04_bonus_dataloader-intuition) |
| 3 · Attention | ★ 3Blue1Brown, [Attention in transformers, step by step](https://www.youtube.com/watch?v=eMlx5fFNoYc) | [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) (live GPT-2 in the browser) | Raschka, [Self-attention from scratch](https://sebastianraschka.com/blog/2023/self-attention-from-scratch.html); [Visual guide to attention variants](https://magazine.sebastianraschka.com/p/visual-attention-variants); [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | repo bonus [02_bonus_efficient-multihead-attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch03/02_bonus_efficient-multihead-attention), [03_understanding-buffers](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch03/03_understanding-buffers) |
| 4 · GPT | ★ Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY) | ★ [LLM Visualization](https://bbycroft.net/llm): a 3D walk through every matrix | [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) | repo bonus [03_kv-cache](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache), [04_gqa](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/04_gqa), [07_moe](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/07_moe) |
| 5 · Pretraining | Karpathy, [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) | | Raschka, [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) and the [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/) | [nanoGPT](https://github.com/karpathy/nanoGPT); repo bonus [03_bonus_pretraining_on_gutenberg](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/03_bonus_pretraining_on_gutenberg), [07_gpt_to_llama](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/07_gpt_to_llama), [11_qwen3](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3) |
| 6 · Classification | | | | repo bonus [02_bonus_additional-experiments](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch06/02_bonus_additional-experiments), [03_bonus_imdb-classification](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch06/03_bonus_imdb-classification) |
| 7 · Instructions | | [Ollama](https://ollama.com) (run the judge model locally) | Raschka, [The 4 main approaches to LLM evaluation](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches); Stanford [Alpaca](https://github.com/tatsu-lab/stanford_alpaca) | repo bonus [04_preference-tuning-with-dpo](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07/04_preference-tuning-with-dpo), [05_dataset-generation](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07/05_dataset-generation); Karpathy's [nanochat](https://github.com/karpathy/nanochat) |
| D · Training loop | | | | repo bonus [04_learning_rate_schedulers](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/04_learning_rate_schedulers), [05_bonus_hparam_tuning](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/05_bonus_hparam_tuning) |
| E · LoRA | | | Raschka, [Improving LoRA: DoRA from scratch](https://magazine.sebastianraschka.com/p/lora-and-dora-from-scratch) | |

## A suggested viewing order

If you only watch four things, watch them in this order, each *after* the matching notebook:

1. 3Blue1Brown, chapter 5 (after notebook 01): the big picture, beautifully animated.
2. Karpathy, the tokenizer video (after notebook 02): why tokenization explains many odd LLM behaviors.
3. 3Blue1Brown, chapter 6 (after notebook 03): attention as geometry.
4. Karpathy, *Let's build GPT* (after notebook 04): the same model, built live in a different style. Seeing
   it built twice, differently, is one of the best ways to make it stick.

## Mini projects, from small to big

1. **Bigram name generator** (notebook 01's mini project, then Karpathy's makemore): a few lines of code.
2. **Your own BPE tokenizer** (`TinyBPE` in `llm_from_scratch/tokenizers.py`, then minbpe): train it on a book
   of your choice and compare the merges with GPT-2's.
3. **Pretrain on Project Gutenberg** (repo bonus `ch05/03`): the chapter 5 loop on real data.
4. **Turn GPT-2 into Llama** (repo bonus `ch05/07_gpt_to_llama`): RoPE, RMSNorm, SwiGLU, grouped-query
   attention, one change at a time.
5. **A KV cache** (repo bonus `ch04/03_kv-cache`): make generation dramatically faster.
6. **DPO on top of chapter 7** (repo bonus `ch07/04`): the preference-tuning step after instruction tuning.
7. **nanochat**: a complete small ChatGPT-style pipeline, tokenizer to web UI.

## Papers behind the book

| Topic | Paper |
|---|---|
| The transformer | Vaswani et al., 2017, [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| Attention before transformers | Bahdanau, Cho & Bengio, 2014, [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) |
| GPT-1 | Radford et al., 2018, [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) |
| GPT-2 | Radford et al., 2019, [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) |
| GPT-3 | Brown et al., 2020, [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) |
| BERT | Devlin et al., 2018, [BERT](https://arxiv.org/abs/1810.04805) |
| Word2Vec | Mikolov et al., 2013, [Efficient Estimation of Word Representations](https://arxiv.org/abs/1301.3781) |
| BPE for language | Sennrich, Haddow & Birch, 2016, [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) |
| Layer normalization | Ba, Kiros & Hinton, 2016, [Layer Normalization](https://arxiv.org/abs/1607.06450) |
| Pre-LN transformers | Xiong et al., 2020, [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) |
| GELU | Hendrycks & Gimpel, 2016, [Gaussian Error Linear Units](https://arxiv.org/abs/1606.08415) |
| Shortcut connections | He et al., 2015, [Deep Residual Learning](https://arxiv.org/abs/1512.03385) |
| Dropout | Srivastava et al., 2014, [Dropout](https://jmlr.org/papers/v15/srivastava14a.html) |
| Adam / AdamW | Kingma & Ba, 2014, [Adam](https://arxiv.org/abs/1412.6980); Loshchilov & Hutter, 2017, [AdamW](https://arxiv.org/abs/1711.05101) |
| Cosine schedules | Loshchilov & Hutter, 2016, [SGDR](https://arxiv.org/abs/1608.03983) |
| Scaling | Kaplan et al., 2020, [Scaling Laws](https://arxiv.org/abs/2001.08361); Hoffmann et al., 2022, [Chinchilla](https://arxiv.org/abs/2203.15556) |
| Instruction tuning and RLHF | Ouyang et al., 2022, [InstructGPT](https://arxiv.org/abs/2203.02155); Taori et al., 2023, [Alpaca](https://crfm.stanford.edu/2023/03/13/alpaca.html) |
| LLM-as-a-judge | Zheng et al., 2023, [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685) |
| Preference tuning | Rafailov et al., 2023, [DPO](https://arxiv.org/abs/2305.18290) |
| LoRA family | Hu et al., 2021, [LoRA](https://arxiv.org/abs/2106.09685); Dettmers et al., 2023, [QLoRA](https://arxiv.org/abs/2305.14314); Liu et al., 2024, [DoRA](https://arxiv.org/abs/2402.09353) |
| After GPT-2 | Su et al., 2021, [RoPE](https://arxiv.org/abs/2104.09864); Zhang & Sennrich, 2019, [RMSNorm](https://arxiv.org/abs/1910.07467); Shazeer, 2020, [GLU variants / SwiGLU](https://arxiv.org/abs/2002.05202); Ainslie et al., 2023, [GQA](https://arxiv.org/abs/2305.13245); Dao et al., 2022, [FlashAttention](https://arxiv.org/abs/2205.14135) |
| Models the book mentions | Touvron et al., 2023, [Llama 2](https://arxiv.org/abs/2307.09288); Llama Team, 2024, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783); Abdin et al., 2024, [Phi-3](https://arxiv.org/abs/2404.14219) |
| Teaching tool | Cho et al., 2024, [Transformer Explainer](https://arxiv.org/abs/2408.04619) |

## Datasets used here

| Dataset | Used in | Source and license |
|---|---|---|
| *The Verdict* (Edith Wharton, 1908) | chapters 2, 5, appendix D | public domain; copy from the book's repository |
| SMS Spam Collection | chapter 6, appendix E | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), CC BY 4.0 |
| 1,100 instruction examples | chapter 7 | the book's repository (`ch07/01_main-chapter-code/instruction-data.json`) |
| GPT-2 weights | chapters 5–7, appendix E | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) on Hugging Face, MIT license |
