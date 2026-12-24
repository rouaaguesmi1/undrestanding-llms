# Appendix E · Parameter-efficient fine-tuning with LoRA

> **In one sentence:** LoRA freezes every pretrained weight and learns, beside each linear layer, a small update made of two thin matrices; on chapter 6's spam task it trains about 2% of the weights and does as well as training many more.

| Before | This appendix | Next |
|---|---|---|
| [Chapter 6](6-classification.md) fine-tuned the top of GPT-2 into a spam classifier; [appendix D](D-training-loop.md) improved the training loop. | Low-rank adaptation (LoRA): the idea, the layer, how to put it into GPT-2, and the spam classifier trained again with it. | [Beyond the book](X-beyond-gpt2.md): what changed in LLMs after GPT-2. |

## The story of the appendix

### E.1 · Introduction to LoRA

Fine-tuning normally changes a weight matrix W by some update ΔW of the same size. For a 768 × 768 layer, that is 589,824 numbers to learn. The LoRA paper observed that the useful updates have a simple structure, so ΔW can be approximated by the product of two thin matrices:
- **A**, with d_in rows and r columns;
- **B**, with r rows and d_out columns.

The **rank** r is small, for example 16. For the 768 × 768 layer that is 768·16 + 16·768 = 24,576 numbers instead of 589,824, about 4%.

During training, W stays frozen and the layer computes its usual output plus the LoRA path: x · W + α · (x · A · B). The factor **α** (alpha) sets how strongly the update counts. The book multiplies by α directly; the original paper uses α / r.

After training there are two options:
- **merge** A · B into W, so the model runs exactly as fast as before;
- **keep** it separate, so one base model can switch between small adapters for different tasks or customers.

![LoRA: freeze W, learn a thin low-rank update A·B beside it](../../figures/appE_lora.png)

*The frozen weight W keeps its pretrained values. Only the thin matrices A and B learn, and their product has W's shape.*

### E.2 · Preparing the dataset

LoRA is tested on chapter 6's task, so the data is the same:
- the balanced SMS spam dataset: 1,045 training, 149 validation and 300 test messages;
- messages padded to 120 tokens;
- batches of 8.

### E.3 · Initializing the model

The model is also the same as in chapter 6: GPT-2 small with OpenAI's weights, and a new 2-class output head. Before any training it scores about 46%, 45% and 49% on the training, validation and test sets, a coin toss.

### E.4 · Parameter-efficient fine-tuning with LoRA

Three small classes do the work:
- **`LoRALayer`** holds A and B. A starts with random values, initialised the same way as `nn.Linear`'s weights; B starts at **zero**. A · B is therefore zero at the start, and the model begins exactly as the pretrained one: LoRA can only add what training finds useful.
- **`LinearWithLoRA`** wraps an existing linear layer and adds the LoRA path to its output.
- **`replace_linear_with_lora`** walks through the whole model and swaps every linear layer for its wrapped version. That includes the query, key, value and output projections in attention, both feed-forward layers in every block, and the output head.

Then the model is frozen:
1. switching off training for all original weights takes the trainable count from 124,441,346 to **0**;
2. adding the LoRA layers (rank 16, α 16) brings it back to **2,666,528**, about 2.1% of the model.

Training reuses chapter 6's `train_classifier_simple` with the same settings: AdamW, a learning rate of 5e-5, a weight decay of 0.1, 5 epochs. Final accuracies: **100.00% training, 96.64% validation, 98.00% test**. Chapter 6 reached 97.21%, 97.32% and 95.67%. The two runs are close, and a point or two is within run-to-run noise.

The run took 12.10 minutes on an M3 MacBook Air, against 5.65 for chapter 6. Fewer trainable weights does not mean less computing: the LoRA path adds work to every forward pass, and on a model this small that extra work outweighs the saving in the backward pass. The book notes that larger models usually do train faster with LoRA.

![Training and validation loss with LoRA](../../figures/result_appE_lora_loss.png)

*Our laptop run. The loss falls as quickly as in chapter 6, with only the low-rank matrices learning.*

## The appendix in one picture

```mermaid
flowchart LR
  a["Pretrained GPT-2, every weight frozen"] --> b["A · B beside each linear layer, B starts at 0"] --> c["Train only A and B: 2.1% of the weights"] --> d["Same accuracy as chapter 6"] --> e["Merge into W, or keep as a swappable adapter"]
```

## Numbers to remember

| Number | What it is |
|---|---|
| 16 and 16 | rank r and alpha α in the book's run |
| 124,441,346 → 0 → 2,666,528 | trainable weights: before, after freezing, after adding LoRA |
| about 2.1% | share of the model that LoRA trains |
| 589,824 vs 24,576 | full update vs rank-16 LoRA for one 768 × 768 layer |
| 100.00 · 96.64 · 98.00% | training, validation and test accuracy with LoRA |
| 12.10 vs 5.65 minutes | LoRA vs chapter 6 on the book's laptop |

## Easy to get wrong

- **Initialising B randomly.** B must start at zero so the model starts unchanged; if A and B are both random, training starts from a damaged model.
- **Freezing after adding LoRA.** That freezes A and B too. Freeze the original weights first, then replace the layers.
- **Expecting LoRA to be faster on a small model.** It saves memory and gradient work, but adds forward-pass computation.
- **Confusing the book's α with the paper's α / r.** With r = 16 and α = 16, the book's update is 16 times stronger than the paper's would be.
- **Forgetting the output head.** `replace_linear_with_lora` wraps it too; in this classifier it is the new 2-class head.

## Check yourself

<details><summary>Why is B initialised to zero?</summary>

So A · B starts at zero, the LoRA path adds nothing, and the model begins exactly as the pretrained one. Training then grows the update from there.

</details>

<details><summary>How many trainable numbers does LoRA add to a 768 × 768 layer at rank 16?</summary>

768 × 16 for A plus 16 × 768 for B: 24,576, instead of 589,824 for a full update.

</details>

<details><summary>Why can LoRA be slower than chapter 6's fine-tuning despite training fewer weights?</summary>

Every forward pass also runs the A · B path in every wrapped layer. On a 124-million-parameter model, that extra work costs more time than the smaller backward pass saves.

</details>

<details><summary>After training, what are the two ways to use the LoRA weights?</summary>

Merge A · B into W, so inference costs nothing extra, or keep them separate as a small adapter and switch adapters on one shared base model.

</details>

<details><summary>Which layers does <code>replace_linear_with_lora</code> change?</summary>

Every `nn.Linear`: the query, key, value and output projections in attention, both feed-forward layers in each block, and the output head.

</details>

## Go further

- **Run it:** [notebook 09_lora](../../notebooks/09_lora.ipynb) builds the three classes and retrains the spam classifier.
- **Play with it:** the LoRA rank explorer in the [study site's fine-tuning section](https://rouaaguesmi1.github.io/undrestanding-llms/#finetune).
- **Read:** [the LoRA paper](https://arxiv.org/abs/2106.09685), and Sebastian Raschka's [LoRA and DoRA from scratch](https://magazine.sebastianraschka.com/p/lora-and-dora-from-scratch).
- **Next:** [Beyond the book · What changed after GPT-2](X-beyond-gpt2.md)
