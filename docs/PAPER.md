# Building a GPT from scratch, reproduced

### A study of Sebastian Raschka's *Build a Large Language Model (From Scratch)*

*Study paper for this repository · December 2026 · unofficial; written in our own words*

## Abstract

*Build a Large Language Model (From Scratch)* (Manning, 2025) explains how a GPT-style language model works by
building one in PyTorch, piece by piece: a tokenizer and data loader, attention, the GPT-2 architecture,
pretraining, loading OpenAI's weights, and fine-tuning for classification and for following instructions.
This paper condenses the book into a single pipeline of five stages and derives the model's 163 million
parameters from its tensor shapes. It also reports a reproduction of the book's experiments on a laptop CPU.

With the book's random seeds, nearly every experiment the book runs on a laptop reproduces exactly:
- the pretraining log at every step the book prints;
- the sampling statistics and generated texts;
- the spam classifier's accuracies of 97.21%, 97.32% and 95.67%;
- appendix D's training log, once the book's own clipping condition is restored.

The exception is appendix E's LoRA run. It matches every printed digit for its first 150 steps, then drifts by
rounding and ends at 96.00% test accuracy against the book's 98.00%.

Exact reproduction turns out to depend on calling the random-number generator in the book's order, not
only on setting the seeds. We list nine errata found along the way and explain several design choices the
book leaves implicit. We close with what changed in open LLM architectures between GPT-2 (2019) and today.

Every number in sections 3 to 5 comes from a notebook in [`../notebooks`](../notebooks) that recomputes it; the
tests in [`../tests`](../tests) pin down the core ones, and [`../figures`](../figures) holds the plots.

---

## 1. What the book sets out to do

The book's premise is that you understand a large language model best by writing one. Its scope is
deliberately the 2019 GPT-2 architecture at its smallest size (124 million parameters), which is small enough to
train for a few minutes on a laptop and close enough to modern models that every idea carries over.

Seven chapters move through three phases:

| Phase | Chapters | What you build |
|---|---|---|
| Building | 1–4 | the vocabulary of ideas, a data pipeline, attention, the GPT model |
| Pretraining | 5 | the training loop, evaluation, text generation, loading GPT-2's weights |
| Fine-tuning | 6–7 | a spam classifier, an instruction-following assistant |

Five appendices support them: A teaches PyTorch, B collects references, C solves the exercises, D adds
learning-rate warmup, cosine decay and gradient clipping, and E replaces full fine-tuning with LoRA.

Some topics stay out of the main text: training a tokenizer, preference tuning and fast inference are left to the
author's bonus material, and multi-GPU training gets a single section of appendix A. Section 8 returns to them.

## 2. The whole pipeline

```
text ─tokenize─▶ token IDs (b, n) ─token + position embeddings─▶ (b, n, 768)
     ─12 transformer blocks─▶ (b, n, 768) ─final layer norm, linear head─▶ logits (b, n, 50,257)
     ├─ training:   cross-entropy against the same IDs shifted by one position
     └─ generation: take the last position, divide by a temperature, keep the top k, sample, append, repeat
```

Every chapter fills in one arrow. Five stages, with the object each produces:

| Stage | Book | Produces | Notebook |
|---|---|---|---|
| 1. Data | ch. 2 | input–target pairs of token IDs, shifted by one | `02_working_with_text` |
| 2. Model | ch. 3–4 | a function from IDs to next-token logits | `03_attention`, `04_gpt_model` |
| 3. Pretraining | ch. 5, app. D | weights that predict text well | `05_pretraining`, `08_training_loop_extras` |
| 4. Pretrained weights | ch. 5 | GPT-2's weights inside our own code | `05_pretraining` |
| 5. Fine-tuning | ch. 6–7, app. E | a classifier; an assistant | `06_finetune_classification`, `07_finetune_instructions`, `09_lora` |

Two shapes explain most of the code. Every transformer block maps `(b, n, d)` to `(b, n, d)`, which is why blocks
stack. Every position's output predicts the *next* token, which is why one forward pass yields `n` training
examples. [SHAPES.md](SHAPES.md) traces every tensor; [DIAGRAMS.md](DIAGRAMS.md) draws the flow.

## 3. Stage by stage

### 3.1 Text to tensors (chapter 2)

**What.** A regular expression splits text into words and punctuation. A vocabulary maps each distinct token
to an integer (1,130 tokens for *The Verdict*, plus `<|endoftext|>` and `<|unk|>`). Byte pair encoding (BPE)
then replaces the hand-made vocabulary: GPT-2's tokenizer starts from 256 bytes and adds 50,000 learned
merges, for 50,257 tokens in all. A sliding window cuts the token stream into inputs of `max_length` tokens;
each target is its input shifted one position right. Finally, an embedding layer turns each ID into a
trainable vector, and a second embedding adds a trainable vector for each *position*.

**Why it is built this way.** BPE never meets an unknown word: anything can be spelled from bytes, so the
`<|unk|>` token disappears. The shift-by-one target turns raw text into supervised data without labels
(self-supervision). In training the book sets the stride equal to `max_length`, so windows do not overlap;
overlapping windows repeat text and encourage memorisation.

**Check.** *The Verdict* has 20,479 characters and 5,145 GPT-2 tokens.

### 3.2 Attention (chapter 3)

**What.** The chapter builds attention in four steps:
1. **Simple self-attention:** score every pair of tokens by a dot product, softmax each row, and replace
   each token by the weighted average of all tokens.
2. **Trainable projections:** project inputs into queries, keys and values with trainable matrices, and
   scale the scores by √d<sub>k</sub>.
3. **Causal attention:** set the scores of future tokens to −∞ before the softmax, and add dropout on the
   weights.
4. **Multi-head attention:** split `d` into `h` heads of `d/h` dimensions, run them in parallel, concatenate,
   and mix with an output projection.

**Why.** Scaling keeps the softmax from saturating. Dot products of `d`-dimensional vectors grow with `d`,
which pushes softmax towards one-hot weights with vanishing gradients. In notebook 03, with `d = 768`, the
largest weight in a row averages 0.97 unscaled and 0.42 scaled. The mask is what makes next-token training
honest: without it, a token could read the answer. Several heads let the model track several relations at
once at the same cost as one big head.

**Check.** The context vector of "journey" in *Your journey starts with one step* is
[0.4419, 0.6515, 0.5683] with raw embeddings, and [0.3061, 0.8210] with the seed-123 projections of
section 3.4.

### 3.3 The GPT architecture (chapter 4)

**What.** A transformer block is: layer norm → masked multi-head attention → dropout → add the input back
(shortcut); then layer norm → feed-forward network (768 → 3,072 → 768 with GELU) → dropout → shortcut.
GPT-2 small stacks 12 blocks between the embeddings and a final layer norm plus a linear head that scores
all 50,257 tokens.

**Why.** Layer norm keeps every token vector at a stable scale, so deep stacks train. Pre-norm placement (norm
*before* each sub-layer, as in GPT-2) trains more stably than the original transformer's post-norm. Shortcut
connections give gradients a direct path. In notebook 04 the first layer of a 5-layer toy network gets a
mean gradient of 0.0002 without shortcuts and 0.2217 with them. The feed-forward expansion holds two thirds
of each block's parameters (section 4).

**Check.** With seed 123, the untrained model continues "Hello, I am" with "Featureiman Byeswickattribute
argue".

### 3.4 Pretraining and decoding (chapter 5)

**What.** The loss is cross-entropy: the average negative log-probability the model gives to the true next
token. An untrained model should score about ln 50,257 ≈ 10.8, and the book measures 10.99 on its data.
Perplexity, e<sup>loss</sup>, reads as the number of tokens the model is hesitating between.

The training loop is: AdamW (learning rate 0.0004, weight decay 0.1), 10 epochs, batches of 2 × 256 tokens,
9 steps per epoch, and an evaluation every 5 steps. It then turns to decoding: temperature divides the
logits before the softmax (below 1 sharpens the distribution, above 1 flattens it), and top-k sampling keeps
only the k best tokens. Finally the chapter maps OpenAI's GPT-2 weights, tensor by tensor, into the book's
own class.

**Why.** *The Verdict* is tiny (5,145 tokens), so the model overfits. Training loss falls to 0.39 while
validation loss bottoms out at 6.13 (step 55, our run) and then rises. That is the honest motivation for
loading pretrained weights: real pretraining costs hundreds of thousands of GPU hours. The book's example,
Llama 2 7B, used 184,320 A100 hours on 2 trillion tokens.

Loading OpenAI's weights forces three configuration changes, each a lesson:
- `context_length = 1024`;
- `qkv_bias = True`;
- the output head reuses the token embedding (weight tying).

**Check.** Training log from 9.781 / 9.933 at step 0 to 0.391 / 6.452 at step 85. With the book's 9-word
toy vocabulary, 1,000 draws at temperature 1 give forward 582, toward 343, closer 73, inches 2.

### 3.5 Fine-tuning for classification (chapter 6)

**What.** The data is the SMS Spam Collection: 4,825 ham and 747 spam messages, balanced to 747 each, split
70/10/20 into 1,045, 149 and 300 messages, and padded with `<|endoftext|>` to 120 tokens (the longest training
message). The 50,257-way head is replaced by a 2-way head. Everything is frozen except the last transformer
block, the final layer norm and the new head: 7,090,946 trainable weights of 124,441,346 (5.7%). The loss
reads only the **last** token's two logits.

**Why the last token.** Under the causal mask, the last position is the only one that has attended to the
whole message. Exercise 6.3 confirms it: classifying from the first token drops test accuracy to 75.00%.
Padding to 1,024 tokens instead of 120 (exercise 6.1) drops it to 78.33%. Unfreezing everything
(exercise 6.2) gains about a point, reaching 96.67%.

**Check.** Accuracy before fine-tuning is 46.25% / 45.00% / 48.75% (chance). After five epochs it is
97.21% / 97.32% / 95.67% (train / validation / test).

### 3.6 Fine-tuning to follow instructions (chapter 7)

**What.** The data is 1,100 instruction–response pairs, split 935 / 55 / 110. Each pair is formatted with
the Alpaca prompt template ("Below is an instruction…", `### Instruction:`, optional `### Input:`,
`### Response:`).

A custom collate function prepares each batch:
- append one `<|endoftext|>` to every example;
- pad to the longest example in the batch;
- shift by one to make the targets;
- replace every padding target except the first with −100, the index that cross-entropy ignores.

The book fine-tunes GPT-2 medium (355M) for 2 epochs (AdamW, learning rate 0.00005, weight decay 0.1). It
then asks Llama 3 8B, served locally by Ollama, to score each of the 110 test answers from 0 to 100.

**Why.** The kept `<|endoftext|>` target teaches the model when to *stop*. Masking padding with −100 keeps
it from learning to predict padding. Using a stronger model as the judge is a practical answer to a hard
problem: free-text answers have no exact label, so accuracy cannot be computed.

**Check.** The book's average score is 50.32. Masking the instruction tokens out of the loss (exercise 7.2)
scored about 4 points worse in the book's run.

**Our run.** We fine-tuned GPT-2 small (124M), which runs on any laptop. It learned the format: all 110 test
answers are short (7 words at the median, 21 at most), and none runs on into template text. It did not gain
knowledge. Asked who wrote *Pride and Prejudice*, it answers "Robert Frost", where the book's medium model
answers correctly. Instruction tuning teaches a model how to answer, not what is true; the facts have to come
from pretraining and model size.

### 3.7 Better loops and LoRA (appendices D and E)

**Appendix D.** It adds three refinements to the training loop:
- **Linear warmup** over the first 20% of steps (27 of 135 in its example), from 0.0001 up to the peak.
- **Cosine decay** from the peak down to 10% of the initial rate.
- **Gradient clipping** to a global L2 norm of 1.0.

A worked example shows the clipping arithmetic: the matrix [[1, 2], [2, 4]] has norm 5, so clipping divides
it by 5. In the GPT example, the largest gradient falls from 0.0411 to 0.0185.

**Appendix E.** LoRA adds a low-rank path beside each frozen linear layer: *x W + α · x A B*. A starts random
and B starts at zero, so training begins exactly at the pretrained model. With rank 16 on every linear layer of
GPT-2 small, the new 2-way head included, only 2,666,528 parameters train (2.1%). The head's own weights stay
frozen at their random start, and its LoRA path does the learning. The book's run reaches 100.00% / 96.64% / 98.00%; ours ends at 99.71% / 97.99% / 96.00% (section 5). It takes 12.10 minutes against 5.65 for chapter 6, although it trains fewer weights (2.7M against
7.1M): every block now has a trainable path, so gradients flow back through all 12 blocks instead of one.

## 4. Where 163 million parameters live

With `V` = 50,257 vocabulary, `C` = 1,024 context, `d` = 768 and `L` = 12 blocks, `qkv_bias = False` and no weight
tying (the book's `GPTModel`):

| Component | Formula | GPT-2 small |
|---|---|---:|
| Token embedding | V·d | 38,597,376 |
| Position embedding | C·d | 786,432 |
| Attention, one block | 4d² + d (Q, K, V, output projection with its bias) | 2,360,064 |
| Feed-forward, one block | 8d² + 5d (d → 4d → d, both biases) | 4,722,432 |
| Two layer norms, one block | 4d | 3,072 |
| **One block** | | **7,085,568** |
| 12 blocks | | 85,026,816 |
| Final layer norm | 2d | 1,536 |
| Output head | d·V (no bias) | 38,597,376 |
| **Total** | | **163,009,536** |
| tie the head to the token embedding | − d·V | 124,412,160 |
| … and add query/key/value biases, as OpenAI's weights do | + 3d per block | 124,439,808 |

At 4 bytes per float32 parameter, the untied model takes 163,009,536 × 4 / 1024² = **621.83 MB**.

Three consequences follow:
- **Small models are embedding-heavy.** Embeddings and head make up almost half (48%) of the untied model. At GPT-3's
  scale the blocks dominate.
- **The feed-forward networks hold two thirds of every block**, which is why mixtures of experts (section 8)
  split *them* rather than attention.
- **The "124M" in GPT-2's name assumes weight tying.** The book's own class does not tie, hence 163M.

The study site's size explorer recomputes the table for any configuration, and test
`tests/test_ch4_model.py` checks it.

## 5. Reproduction on a laptop CPU

**Setup.** A Windows 11 laptop with an Intel Core i7-11370H, running PyTorch 2.12 (CPU build) on Python 3.12.
Everything ran on the CPU. That matters for exactness: on a GPU, dropout draws its masks from a different
random-number generator, so a run with dropout cannot match the book's CPU logs digit for digit. Each notebook was executed
top to bottom with `python scripts/build_notebooks.py --execute`, with the book's seeds and full training
lengths. Outputs are stored in the notebooks.

| Experiment | The book | This repository | |
|---|---|---|---|
| A · toy network: parameters, first logits | 2,213; [−0.1670, 0.1001, −0.1219] | same | exact |
| 2 · *The Verdict*: characters, BPE tokens, simple vocabulary | 20,479; 5,145; 1,130 | same | exact |
| 3 · context vector of "journey": raw, then projected | [0.4419, 0.6515, 0.5683]; [0.3061, 0.8210] | same | exact |
| 4 · parameters; memory; untrained text | 163,009,536; 621.83 MB; "Featureiman Byeswickattribute argue" | same | exact |
| 4 · first-layer gradient without / with shortcuts | 0.0002 / 0.2217 | same | exact |
| 5 · initial training / validation loss | 10.98758 / 10.98111 | same | exact |
| 5 · training log, six printed checkpoints | 9.781/9.933 … 0.391/6.452 | identical at all six | exact |
| 5 · 1,000 draws at temperature 1; pizza at temperature 5 | 582 / 343 / 73 / 2; 32 | same | exact |
| 5 · text from loaded GPT-2 weights | "…toward finding an ideal new way to practice something!" | same | exact |
| 5 · training time | about 5 min (MacBook Air) | 7.68 min | hardware |
| 6 · accuracy before training | 46.25 / 45.00 / 48.75% | same | exact |
| 6 · accuracy after 5 epochs, and every logged loss | 97.21 / 97.32 / 95.67% | same | exact |
| 6 · training time | 5.65 min (M3 MacBook Air) | 19.12 min | hardware |
| 7 · instruction data: entries; train / validation / test | 1,100; 935 / 55 / 110 | same | exact |
| 7 · fine-tuning time, GPT-2 small, 2 epochs | 5.74 min (M3 MacBook Air CPU) | 19.92 min | hardware |
| 7 · judge score, GPT-2 medium | 50.32 | not run (needs Ollama; our default model is small) | |
| D · largest gradient before / after clipping | 0.0411 / 0.0185 | same | exact |
| D · 15-epoch run with warmup, cosine decay, clipping | 10.934/10.939 … 0.041/6.915 | same with `book_clipping=True`; 0.035/6.937 with the fix | exact |
| E · trainable parameters with LoRA rank 16 | 2,666,528 | same | exact |
| E · accuracy before training; first logged losses | 46.25 / 45.00 / 48.75%; 3.820 / 3.462 | same | exact |
| E · training log, steps 0 to 500 | 3.820/3.462 … 0.001/0.147 | identical through step 150, then drifting (0.001/0.178 at step 500) | rounding |
| E · accuracy after 5 epochs | 100.00 / 96.64 / 98.00% | 99.71 / 97.99 / 96.00% | rounding |
| E · training time | 12.10 min (M3 MacBook Air) | 41.61 min (partly sharing the CPU) | hardware |

**Why exact reproduction is possible, and what it takes.** Seeds alone are not enough. PyTorch draws from
one global random-number generator for model initialisation, dropout, *and* the shuffling of every data
loader, which draws a fresh seed each time a loader is iterated. Any extra or missing draw shifts everything
after it. Two places in the book make this bite:

- **Appendix D.** The clipping demonstration uses `input_batch` and `target_batch` *left over from the
  previous loops*, so notebook 08 replays those loops instead of taking a fresh batch.
- **Appendix E.** LoRA's matrix A is initialised from the global generator *after* the book measures the
  untrained model's accuracy, which iterates shuffled loaders. Skipping that check, which looks like a harmless
  diagnostic, changes A and every number after it.

**One step of clipping, measured.** Our training loop clips from the step where warmup ends (step 27); the
printed book starts one step later (erratum 8). With everything else equal, the two runs agree through step
25 and part at step 30 (training loss 4.617 with the fix, 5.224 without). They end at 0.035 / 6.937 and
0.041 / 6.915, and the second is the book's last line digit for digit. So that single step explains the
whole difference, and it shows how sensitive a short run is to one large update right after warmup.

**Where exactness ends: LoRA.** Appendix E's run matches the book to every printed digit for its first 150 of
600 steps. At step 200 the training loss reads 0.007 against the book's 0.008; from there the runs drift apart
and end two points apart on the test set (96.00% against 98.00%, six messages out of 300). A logic difference
would show from the first steps. More likely, LoRA's extra matrix products in every layer, with gradients
flowing back through all 12 blocks, round differently on our Intel CPU than on the book's Apple M3, and
training amplifies the difference. Chapter 6, which trains only the last block, stayed exact for all 600 of
its steps.

Timings differ for the obvious reason: our CPU is slower than the book's M3 MacBook Air, by a steady factor of
about 3.4 (19.12 against 5.65 minutes in chapter 6, 19.92 against 5.74 in chapter 7).

## 6. Errata and pitfalls found while reproducing

All are fixed or worked around in `llm_from_scratch/` with a comment, and none changes the book's ideas.

1. **Chapter 2, `SimpleTokenizerV1.encode`.** Its regular expression omits `:` and `;`, which the vocabulary
   builder splits on. A word followed by a colon stays glued to it, is not in the vocabulary, and raises a
   `KeyError`.
2. **Chapter 5, top-k in `generate`.** `min_val = top_logits[:, -1]` drops a dimension. With more than one
   sequence in the batch, the comparison with `logits` broadcasts wrongly and fails. `top_logits[:, -1:]`
   fixes it.
3. **Chapter 6, loading the classifier.** `torch.load("review_classifier.pth, map_location=device")` closes
   the quotation mark in the wrong place, so the file name includes `, map_location=device`.
4. **Chapter 6, `classify_review`.** It reads the context length as `model.pos_emb.weight.shape[1]`, which is
   the embedding size (768), not the context length (`shape[0]`, 1,024). It only matters when `max_length`
   exceeds 768.
5. **Appendix C, solution to exercise 7.1.** A stray `tokenizer=tokenizer` line sits inside the loop that collects
   the test responses. It is harmless (the variable is assigned to itself) but reads like a broken function call.
6. **Appendix D, warmup steps.** The text says "20 warmup steps" after code that computes 27 (an earlier
   `warmup_steps = 20` line is left over).
7. **Appendix D, peak learning rate.** The final run defines `peak_lr = 5e-4` but builds AdamW without a
   learning rate. The training function reads the peak from the optimizer, so the real peak is AdamW's
   default, 0.001.
8. **Appendix D, clipping.** It starts at `global_step > warmup_steps`, which skips clipping on the step
   where warmup ends. The book's repository now defaults to `>=` and keeps the original behind a flag. We do
   the same: `train_model(..., book_clipping=True)` restores the printed condition, and section 5 measures
   the difference.
9. **Appendix E, listing E.7.** It passes `tokenizer=tokenizer` to `train_classifier_simple`, but chapter 6
   defines that function without such a parameter, so the call raises a `TypeError` as printed.

Not an error, but a trap: the book's LoRA layer scales its update by α. The LoRA paper scales by α / r, so
α = r = 16 in the book corresponds to α = 256 in the paper's convention.

## 7. The threads that tie the chapters together

1. **Next-token prediction is the only objective.** The sliding window creates its examples, the mask keeps
   it honest, the head makes the guess, cross-entropy grades it. Instruction tuning is the same objective
   on different text.
2. **Shapes stay constant through the blocks**, `(b, n, d)` in and out, so depth is just repetition.
3. **The last position has seen everything**, so generation reads it and the classifier uses it.
4. **`<|endoftext|>` has three jobs:** separating documents, padding batches and signalling "stop".
5. **Cross-entropy appears three times:** over 50,257 classes, over 2 classes, and with ignored positions.
6. **Fine-tuning is a choice of what to unfreeze:** everything, one block and a head, or low-rank adapters.
7. **Small data, real code.** Every loop is the real algorithm at toy scale; real pretraining changes the data
   and the hardware, not the ideas.

[BOOK_IN_ONE_PAGE.md](BOOK_IN_ONE_PAGE.md) expands each chapter to a page-sized summary.

## 8. What changed after GPT-2

The skeleton the book builds is still the skeleton of open models in 2026: token embeddings, a stack of
pre-norm blocks of attention plus a feed-forward network, and a linear head trained on next-token
prediction. What changed is nearly every part inside it:

| Part | GPT-2, as in the book | Typical open model, 2024–2026 | Why |
|---|---|---|---|
| Positions | learned absolute embeddings, 1,024 slots | **RoPE**: rotate queries and keys by position-dependent angles | relative positions; extends to longer contexts (with scaling tricks such as YaRN) |
| Normalisation | LayerNorm | **RMSNorm** (no mean, no shift); often extra norms on queries and keys (Qwen3, OLMo 2, Gemma 3) | cheaper, equally stable |
| Feed-forward | GELU network, 4× wider | **SwiGLU**: a gated network with three matrices instead of two | better quality for the same compute |
| Attention | multi-head, every head with its own keys and values | **grouped-query attention** (heads share keys and values); latent compression (**MLA**, DeepSeek); sliding-window attention (Mistral 7B), often interleaved with full-attention layers (Gemma 3, gpt-oss); some layers swapped for linear attention (Gated DeltaNet in Qwen3-Next) | a smaller **KV cache**, the memory that limits long contexts |
| Feed-forward at scale | one network per block | **mixture of experts**: many feed-forward experts, a router picks a few per token (Mixtral, DeepSeek-V3, Qwen3, gpt-oss) | more parameters at the same cost per token |
| Biases, tying | biases everywhere; tied head | biases mostly gone; tying common in small models, rarer in large ones | simplicity; the head is a small share of a big model |
| Vocabulary | 50,257 | about 128k (Llama 3), about 152k (Qwen), 262k (Gemma 3) | fewer tokens per text, better multilingual coverage |
| Context | 1,024 tokens | 32k–128k and more | RoPE scaling, KV-cache savings, FlashAttention |
| Training data | GPT-2: WebText, about 40 GB; GPT-3: 300B tokens | 15T+ tokens for Llama 3; small models trained far past the Chinchilla optimum of about 20 tokens per parameter | cheaper inference for a given quality |
| Post-training | instruction tuning (ch. 7) | instruction tuning, then preference tuning (RLHF, DPO), then reinforcement learning with verifiable rewards for **reasoning models** (DeepSeek-R1) | helpful, safer, better at multi-step problems |
| Inference | recompute everything for each new token | **KV cache**, FlashAttention, quantised weights | speed and memory |

Most of these changes are short edits to the book's code, which is the best evidence that the book teaches the
right foundations. The book's repository implements them one at a time:
- `ch05/07_gpt_to_llama` (RoPE, RMSNorm, SwiGLU, grouped-query attention);
- `ch04/03_kv-cache`, `ch04/04_gqa`, `ch04/05_mla`, `ch04/06_swa`, `ch04/07_moe` and `ch04/08_deltanet`;
- full models in `ch05/11_qwen3`, `ch05/12_gemma3` and `ch05/13_olmo3`.

The author's companion book, *Build a Reasoning Model (From Scratch)*, picks up at the post-training row.

## 9. Limitations

**Of the book.**
- The pretraining chapter can only show overfitting: a laptop cannot pretrain anything useful, so the
  pretrained weights come from OpenAI.
- The architecture is 2019's.
- The judge-based evaluation of chapter 7 depends on a second model and is noisy run to run.
- Each fine-tuning result is a single run, so differences of a point or two (section 3.5, appendix E) are
  within the noise of a 300-message test set, where one message is a third of a point.

**Of this reproduction.**
- It ran on one CPU, so GPU nondeterminism was not tested.
- Appendix E's run shared the CPU with another training run for part of its 42 minutes, so that time is an
  upper bound.
- Notebook 07 defaults to GPT-2 small, where the book uses medium, so its numbers are not comparable to the
  book's. Set `LLMFS_CH7_MODEL="gpt2-medium (355M)"` for the book's setup.
- The Ollama judge only runs when Ollama is installed.

## 10. References

- Raschka, S. (2025). *Build a Large Language Model (From Scratch)*. Manning. Code:
  [github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch).
- Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Radford, A. et al. (2018). [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf).
- Radford, A. et al. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Brown, T. et al. (2020). [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165).
- Sennrich, R., Haddow, B., Birch, A. (2016). [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909).
- Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). [Layer Normalization](https://arxiv.org/abs/1607.06450).
- Xiong, R. et al. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745).
- Hendrycks, D., Gimpel, K. (2016). [Gaussian Error Linear Units](https://arxiv.org/abs/1606.08415).
- He, K. et al. (2015). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- Loshchilov, I., Hutter, F. (2017). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101); (2016) [SGDR](https://arxiv.org/abs/1608.03983).
- Pascanu, R., Mikolov, T., Bengio, Y. (2013). [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063).
- Almeida, T. A., Gómez Hidalgo, J. M., Yamakami, A. (2011). Contributions to the study of SMS spam filtering. [UCI dataset page](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
- Taori, R. et al. (2023). [Alpaca](https://crfm.stanford.edu/2023/03/13/alpaca.html).
- Zheng, L. et al. (2023). [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685).
- Hu, E. et al. (2021). [LoRA](https://arxiv.org/abs/2106.09685); Dettmers, T. et al. (2023). [QLoRA](https://arxiv.org/abs/2305.14314); Liu, S.-Y. et al. (2024). [DoRA](https://arxiv.org/abs/2402.09353).
- Kaplan, J. et al. (2020). [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361); Hoffmann, J. et al. (2022). [Training Compute-Optimal LLMs](https://arxiv.org/abs/2203.15556).
- Su, J. et al. (2021). [RoFormer: rotary position embedding](https://arxiv.org/abs/2104.09864); Peng, B. et al. (2023). [YaRN](https://arxiv.org/abs/2309.00071).
- Zhang, B., Sennrich, R. (2019). [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467).
- Shazeer, N. (2020). [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202).
- Ainslie, J. et al. (2023). [GQA](https://arxiv.org/abs/2305.13245); DeepSeek-AI (2024). [DeepSeek-V2 (multi-head latent attention)](https://arxiv.org/abs/2405.04434).
- Jiang, A. Q. et al. (2023). [Mistral 7B](https://arxiv.org/abs/2310.06825); (2024). [Mixtral of Experts](https://arxiv.org/abs/2401.04088).
- Dao, T. et al. (2022). [FlashAttention](https://arxiv.org/abs/2205.14135).
- Grattafiori, A. et al. (2024). [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783).
- Ouyang, L. et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155); Rafailov, R. et al. (2023). [Direct Preference Optimization](https://arxiv.org/abs/2305.18290).
- DeepSeek-AI (2025). [DeepSeek-R1](https://arxiv.org/abs/2501.12948).
- Raschka, S. [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison).
