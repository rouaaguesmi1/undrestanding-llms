# Chapter 5 · Pretraining on unlabeled data

> **In one sentence:** Training means lowering one number, the cross-entropy loss on the next token; the chapter measures it, writes the training loop, trains on a short story until the model memorises it, controls randomness with temperature and top-k, and finally loads OpenAI's pretrained GPT-2 weights.

| Before | This chapter | Next |
|---|---|---|
| [Chapter 4](4-gpt-model.md) built GPT-2 small, which generates nonsense because its weights are random. | The loss, training and validation sets, the training loop, decoding strategies, saving and loading, and OpenAI's weights. | [Chapter 6](6-classification.md) fine-tunes the pretrained model into a spam classifier. |

## The story of the chapter

### 5.1 · Evaluating generative text models

**Using GPT to generate text.** Training uses a context of 256 tokens instead of 1,024, so it fits on a laptop. Two helpers, `text_to_token_ids` and `token_ids_to_text`, convert between strings and tensors. Before training, "Every effort moves you" continues as gibberish ("rentingetic", "refres" and similar).

**The loss.** Training needs one number that says how wrong the model is. For each position:
1. the model outputs logits, and softmax turns them into probabilities over all 50,257 tokens;
2. we read off the probability the model gave to the *correct* next token;
3. we take its logarithm.

Averaged over all positions and negated, this is the **cross-entropy loss**: 0 when the model gives the right token probability 1, and larger the less probability it gives. The book's two examples ("every effort moves" → " effort moves you", "I really like" → " really like chocolate") give a loss of **10.7940** before training. PyTorch's `cross_entropy` does all of this in one call, from the logits.

**Perplexity** is e to the power of the loss. Here e^10.7940 ≈ 48,726: the model is as unsure as if it chose among about 48,726 equally likely tokens, nearly the whole vocabulary of 50,257.

![Cross-entropy loss, computed by hand](../../figures/ch5_loss_pipeline.png)

*Logits, then probabilities, then the probability of each correct token, its logarithm, the average and the minus sign: that is cross-entropy.*

<!-- viz: xent -->

**Training and validation losses.** The story is split into 90% for training and 10% for validation, each cut into windows of 256 tokens. The **validation loss** comes from text the model never trains on, so it shows whether the model learns general patterns or only memorises. Before training, both losses are about 11 (10.98758 and 10.98111). That is close to ln(50,257) ≈ 10.8, the loss of guessing uniformly.

### 5.2 · Training an LLM

`train_model_simple` is appendix A's loop with three things added:
- it evaluates both losses every few steps;
- it counts the tokens seen;
- it prints a sample text after each epoch, to watch progress with your own eyes.

The optimizer is **AdamW**, with a learning rate of 0.0004 and a weight decay of 0.1. Adam gives each weight its own adaptive step size; the W stands for weight decay, which gently pulls the weights towards zero.

After 10 epochs, about 5 minutes on a MacBook Air, the **training loss falls from 9.781 to 0.391**, but the **validation loss stops improving around 6.1 and ends at 6.452**. The model has **overfitted**: it memorised a 5,145-token story instead of learning English. Its samples repeat whole passages of the story word for word. Real pretraining avoids this with billions of tokens, far more text than the model can memorise.

![Training and validation loss during pretraining](../../figures/result_ch5_pretraining_loss.png)

*Training loss keeps falling. Validation loss stops improving after about half of the run: from then on the model memorises the story rather than learning the language.*

### 5.3 · Decoding strategies to control randomness

Greedy decoding always picks the most likely token, so it writes the same text every time and easily repeats itself. Two tools add controlled randomness.

**Temperature scaling.** Divide the logits by a temperature T before softmax, then *sample* a token from the probabilities (`torch.multinomial`) instead of taking the maximum:
- T below 1 sharpens the distribution towards the top choice;
- T above 1 flattens it, so unlikely tokens come up more often.

On the book's nine-word toy vocabulary, 1,000 draws at T = 1 give "forward" 582 times, "toward" 343 times and "closer" 73 times. At T = 5, even "pizza" turns up about 4% of the time.

![Temperature reshapes the next-token distribution](../../figures/ch5_temperature.gif)

*Low temperatures pile the probability onto the top token; high temperatures spread it towards the long tail.*

**Top-k sampling.** Keep only the k highest logits and set all the others to minus infinity before softmax. With k = 3, only "forward", "toward" and "closer" (logits 6.75, 6.28 and 4.51) can be sampled. Top-k blocks the absurd choices while keeping some variety.

![Top-k sampling](../../figures/ch5_topk.png)

*Only the k best logits survive; after softmax, all the probability is shared among them.*

The new `generate` function combines both, and can stop early at an end-of-text token. With top-k 25 and temperature 1.4 the story-trained model writes "Every effort moves you stand to work on surprise, a one of us had gone with random-": varied, if not yet sensible.

### 5.4 · Loading and saving model weights in PyTorch

Save the weights with `torch.save(model.state_dict(), "model.pth")` and load them into a freshly built model with `load_state_dict`. To *resume* training later, save the optimizer's state too, in one file, `model_and_optimizer.pth`. AdamW keeps extra statistics for every weight, and without them it restarts cold.

### 5.5 · Loading pretrained weights from OpenAI

Pretraining a useful model costs far more than a laptop can do, but OpenAI published GPT-2's weights in four sizes: 124M, 355M, 774M and 1558M. A download script fetches the TensorFlow checkpoint and returns two parts:
- the **settings**: vocabulary 50,257, context 1,024, vector size 768, 12 heads, 12 layers;
- the **parameters**, as named arrays.

`load_weights_into_gpt` copies each array into the matching layer of the book's `GPTModel`, checking every shape. There are a few twists:
- the configuration must switch to a context of 1,024 and turn on the query, key and value bias, which OpenAI's model has;
- OpenAI stores the query, key and value weights in one combined matrix, so it is split in three with `np.split`;
- several matrices must be transposed;
- the output head takes the token embedding's weights, because GPT-2 ties them.

With the real weights, "Every effort moves you" continues as "Every effort moves you toward finding an ideal new way to practice something!", fluent English. Chapters 6 and 7 start from this model.

![Loading OpenAI's GPT-2 into the book's model](../../figures/ch5_weight_mapping.png)

*Each array of OpenAI's checkpoint has a matching layer in `GPTModel`. The twists are the combined query–key–value matrix, the transposes and the tied output head.*

## The chapter in one picture

```mermaid
flowchart LR
  a["Logits"] --> b["Cross-entropy loss"] --> c["Training loop with AdamW"] --> d["Watch training vs validation loss"] --> e["Sample with temperature and top-k"] --> f["Save, or load OpenAI's weights"]
```

## Numbers to remember

| Number | What it is |
|---|---|
| 10.7940 and 48,725.8 | loss and perplexity of the untrained model on the two examples |
| ln(50,257) ≈ 10.8 | the loss of a model that guesses uniformly |
| 256 | context length used for training in this chapter (GPT-2 uses 1,024) |
| 0.0004 and 0.1 | AdamW learning rate and weight decay |
| 9.781 → 0.391 | training loss over 10 epochs |
| 6.452 | final validation loss: the model memorised the story |
| 582, 343, 73 | "forward", "toward", "closer" in 1,000 draws at temperature 1 |
| 124M, 355M, 774M, 1558M | the GPT-2 sizes OpenAI released |

## Easy to get wrong

- **A low training loss is not the goal.** If validation loss stops falling, the model is memorising.
- **Temperature is applied to logits, before softmax,** not to probabilities.
- **Top-k uses minus infinity, not zero,** so the removed tokens get exactly zero probability after softmax.
- **`cross_entropy` takes logits and flat shapes:** (batch × tokens, vocabulary) for the logits and (batch × tokens) for the targets.
- **Resuming training needs the optimizer's state as well as the model's,** or AdamW starts over.
- **Loading OpenAI's weights needs `qkv_bias=True` and a context of 1,024,** or the shapes do not match.
- **Perplexity is e to the loss,** so small changes in loss are large changes in perplexity.

## Check yourself

<details><summary>What is the loss of a model that spreads its probability evenly over all 50,257 tokens?</summary>

−ln(1/50,257) = ln(50,257) ≈ 10.8. An untrained model starts close to this.

</details>

<details><summary>Training loss 0.391, validation loss 6.452. What happened, and what would fix it?</summary>

Overfitting: the model memorised the training text. More (and more varied) data fixes it best. Fewer epochs, or stopping where the validation loss is lowest, also help.

</details>

<details><summary>What does a temperature of 0.1 do? And 5?</summary>

Dividing by 0.1 multiplies the gaps between logits by 10, so sampling becomes almost greedy. Dividing by 5 shrinks the gaps, so rare tokens, even "pizza", get sampled.

</details>

<details><summary>Why save the optimizer's state as well as the model's?</summary>

AdamW keeps running statistics for every weight to adapt its step sizes. Without them, resumed training behaves as if it had just started, often with a jump in the loss.

</details>

<details><summary>Why can we skip expensive pretraining in the rest of the book?</summary>

OpenAI published GPT-2's pretrained weights. Mapping them into the book's `GPTModel` gives a model that already writes fluent English, ready for fine-tuning.

</details>

## Go further

- **Run it:** [notebook 05_pretraining](../../notebooks/05_pretraining.ipynb) trains the model (our CPU run matches every loss the book prints) and loads OpenAI's weights.
- **Play with it:** temperature and top-k in the [study site's opening panel](https://rouaaguesmi1.github.io/undrestanding-llms/#top), and the loss curves under [Training](https://rouaaguesmi1.github.io/undrestanding-llms/#training).
- **Watch:** Andrej Karpathy, [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU).
- **Build:** [pretraining on Project Gutenberg](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/03_bonus_pretraining_on_gutenberg), the same loop on far more text.
- **Next:** [Chapter 6 · Fine-tuning for classification](6-classification.md)
