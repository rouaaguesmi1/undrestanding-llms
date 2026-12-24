# Appendix D · Adding bells and whistles to the training loop

> **In one sentence:** Three small changes make training more stable: start with a small learning rate and warm it up, let it glide down along a cosine curve, and clip the gradient so that no single step can be too large.

| Before | This appendix | Next |
|---|---|---|
| [Chapter 5](5-pretraining.md) trained with a fixed learning rate and no limit on the gradients. | Learning-rate warmup, cosine decay, gradient clipping, and a training function that combines all three. | [Appendix E](E-lora.md) fine-tunes with a small fraction of the weights. |

## The story of the appendix

The three techniques are standard in real LLM training. The appendix adds them to chapter 5's pretraining set-up: the same model, the same short story and the same data loaders.

### D.1 · Learning rate warmup

At the start the weights are random, the gradients are large and erratic, and big steps can throw training off course. **Warmup** starts with a small learning rate and raises it in equal steps until it reaches the chosen peak.

In the book's demo:
- the learning rate climbs from 0.0001 to a peak of 0.01;
- the climb lasts 20% of the run: 15 epochs of 9 batches make 135 steps, so warmup takes the first 27.

### D.2 · Cosine decay

After warmup, the learning rate is lowered gradually. **Cosine decay** follows half a cosine curve, from the peak down to a minimum:
- slowly at first;
- faster in the middle;
- slowly again at the end.

The demo's minimum is a tenth of the starting rate. Small steps near the end help the model settle instead of overshooting the low points of the loss.

![Appendix D's learning-rate schedule: warm up, then glide down](../../figures/appD_lr_schedule.png)

*A straight climb during warmup, then half a cosine down to the minimum. This is the schedule of section D.4's training run.*

### D.3 · Gradient clipping

Sometimes one batch produces a huge gradient, and one huge step can undo a lot of training. **Gradient clipping** limits the length of the gradient:
1. view every gradient in the model as one long vector;
2. compute its length, the **L2 norm**: the square root of the sum of all squares;
3. if the length is above a limit, `max_norm`, scale every gradient down by the same factor so the length equals the limit.

The direction does not change, only the size of the step.

The book's small example is the gradient matrix [[1, 2], [2, 4]]. Its norm is √(1 + 4 + 4 + 16) = 5. With `max_norm=1` every entry is divided by 5, giving [[0.2, 0.4], [0.4, 0.8]]. In the real GPT, `torch.nn.utils.clip_grad_norm_` brings the largest single gradient down from 0.0411 to 0.0185.

![Gradient clipping: same direction, capped length](../../figures/appD_grad_clipping.png)

*A gradient of length 5 is scaled to length 1. It still points the same way; the step is just shorter.*

<!-- viz: clip -->

### D.4 · The modified training function

`train_model` is chapter 5's `train_model_simple` with the three additions:
- **before each step,** it computes the learning rate (warmup, then cosine decay) and writes it into the optimizer;
- **after the backward pass,** it clips the gradients to a norm of 1.0, but only once warmup is over;
- **throughout,** it records the learning rate, so the schedule can be plotted.

The peak learning rate is read from the optimizer itself, so it is whatever rate the optimizer was created with. The training run uses a start and minimum of 1e-5, and 15 epochs. It ends with a training loss of 0.041 and a validation loss of 6.915. On a story this short the model still memorises the text: these techniques make training steadier, but they cannot replace more data.

![The schedule and the losses of the training run](../../figures/result_appD_training.png)

*Our laptop run: the learning rate the function actually used (left) and the losses (right). The run ends at 0.035 and 6.937, close to the book's 0.041 and 6.915.*

## The appendix in one picture

```mermaid
flowchart LR
  a["Small learning rate"] --> b["Linear warmup to the peak"] --> c["Cosine decay to the minimum"] --> d["Clip the gradient norm to 1"] --> e["Steadier training"]
```

## Numbers to remember

| Number | What it is |
|---|---|
| 20% | share of the steps used for warmup |
| 27 of 135 | warmup steps in the book's run (15 epochs × 9 batches) |
| 0.0001 → 0.01 | the demo's warmup, from the starting to the peak learning rate |
| 0.1 × start | the demo's minimum learning rate at the end of the cosine |
| 5 | the norm of [[1, 2], [2, 4]]; clipping to 1 divides it by 5 |
| 0.0411 → 0.0185 | largest gradient in the GPT before and after clipping |
| 0.041 and 6.915 | training and validation loss at the end of the run |

## Easy to get wrong

- **The peak learning rate comes from the optimizer.** In the book's D.4 code a variable `peak_lr = 5e-4` is defined, but the optimizer is created without a learning rate, so the real peak is AdamW's default, 0.001.
- **Clipping limits the whole gradient's length, not each value.** Every entry is scaled by the same factor.
- **Clipping goes after `loss.backward()` and before `optimizer.step()`,** or it clips nothing.
- **Warmup is counted in steps, not epochs.** With 9 batches per epoch, 27 steps is 3 epochs.
- **A better schedule does not fix overfitting.** The validation loss is still high because the dataset is tiny.

## Check yourself

<details><summary>Why warm up the learning rate instead of starting at the peak?</summary>

At the start the weights are random and the gradients large and unreliable. Small steps first keep the early updates from pushing the model into a bad region.

</details>

<details><summary>What does cosine decay do near the end of training, and why does that help?</summary>

It makes the learning rate small, so the last steps are fine adjustments. The model can settle near a low point of the loss instead of jumping around it.

</details>

<details><summary>A gradient has norm 10 and <code>max_norm=1</code>. What happens to it?</summary>

Every entry is divided by 10: same direction, length 1. A gradient whose norm is already below 1 is left unchanged.

</details>

<details><summary>With 15 epochs of 9 batches and 20% warmup, how many warmup steps are there?</summary>

int(0.2 × 135) = 27.

</details>

<details><summary>Where in the loop does clipping go?</summary>

After `loss.backward()`, which computes the gradients, and before `optimizer.step()`, which uses them.

</details>

## Go further

- **Run it:** [notebook 08_training_loop_extras](../../notebooks/08_training_loop_extras.ipynb) plots the schedule, clips the gradients and runs the full training.
- **Play with it:** the learning-rate schedule explorer under [Training](https://rouaaguesmi1.github.io/undrestanding-llms/#training) on the study site.
- **Read:** [SGDR](https://arxiv.org/abs/1608.03983), the paper behind cosine schedules.
- **Build:** [learning-rate schedulers](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/04_learning_rate_schedulers) (repository bonus).
- **Next:** [Appendix E · Parameter-efficient fine-tuning with LoRA](E-lora.md)
