# Chapter 4 · Implementing a GPT model from scratch to generate text

> **In one sentence:** GPT is the chapter 2 embeddings, twelve identical transformer blocks (attention plus a feed-forward network, each wrapped in layer normalization and a shortcut) and a final layer that scores every word in the vocabulary; the untrained model already generates text, though nonsense.

| Before | This chapter | Next |
|---|---|---|
| [Chapter 3](3-attention.md) built multi-head causal attention. | Layer normalization, GELU and the feed-forward network, shortcut connections, the transformer block, the full GPT-2 small, and a first text generator. | [Chapter 5](5-pretraining.md) trains the model so the text makes sense. |

## The story of the chapter

### 4.1 · Coding an LLM architecture

The whole model is described by one small dictionary, `GPT_CONFIG_124M`, the settings of the smallest GPT-2:
- a vocabulary of 50,257 tokens;
- a context of 1,024 tokens;
- vectors of 768 numbers;
- 12 attention heads and 12 layers;
- a dropout rate of 0.1;
- no bias in the query, key and value layers.

The chapter first writes a `DummyGPTModel` with placeholder parts, to fix the overall shape before filling it in. The test input is two four-token texts, "Every effort moves you" and "Every day holds a". The model returns a tensor of shape (2, 4, 50257): for each text and each position, one score per vocabulary word. Those scores, the **logits**, are the model's guess for the next token.

![GPT-2 small, end to end](../../figures/gpt_architecture.png)

*Token and position embeddings go in at the bottom, twelve transformer blocks transform them, and the output head turns each final vector into 50,257 logits.*

### 4.2 · Normalizing activations with layer normalization

Deep networks train badly when the values passed between layers drift too large or too small: gradients vanish or explode. **Layer normalization** rescales each token's vector to a mean of 0 and a variance of 1, across its 768 numbers.

The book shows it on a small Linear-plus-ReLU layer's output, then writes a `LayerNorm` class with three additions:
- a tiny `eps` (1e-5) added to the variance, so it never divides by zero;
- a trainable **scale**, starting at 1, and **shift**, starting at 0, so the model can undo the normalization where that helps;
- the *biased* variance (`unbiased=False`), which divides by n instead of n − 1. It matches how OpenAI computed GPT-2, which matters when their weights are loaded in chapter 5.

Unlike batch normalization, layer normalization treats each example on its own, so it works the same with any batch size.

![Layer normalization: before and after](../../figures/ch4_layernorm.png)

*Each token's vector is shifted to mean 0 and scaled to variance 1. The trainable scale and shift can then move it wherever training prefers.*

<!-- viz: layernorm -->

### 4.3 · Implementing a feed-forward network with GELU activations

After attention has mixed information *between* tokens, a small **feed-forward network** processes each token *on its own*. It has three steps:
1. widen the vector four times, from 768 to 3,072 numbers;
2. apply a non-linear activation;
3. shrink it back to 768.

The wide middle gives the model room to compute richer features.

The activation is **GELU** rather than ReLU:
- ReLU cuts every negative number to zero, with a sharp corner at 0;
- GELU is smooth and lets small negative values through, so neurons with negative inputs still receive gradient and keep learning.

GPT-2 uses a fast approximation of GELU built from tanh, and the book codes that formula.

![GELU and ReLU](../../figures/ch4_gelu_relu.png)

*ReLU has a sharp corner at zero and is flat for every negative input. GELU is smooth and dips slightly below zero.*

### 4.4 · Adding shortcut connections

In a deep network the gradient shrinks a little at every layer on its way back. By the first layers, almost nothing is left to learn from: the **vanishing gradient** problem.

A **shortcut** (also called residual or skip connection) adds a layer's input to its output, so the signal has a direct path around every layer. The book measures the effect on a five-layer network: the average gradient in the first layer is about 0.0002 without shortcuts and about 0.22 with them, over a thousand times larger.

![Gradients with and without shortcut connections](../../figures/ch4_shortcut_gradients.png)

*Without shortcuts, the gradient fades towards the first layer. With them, every layer gets a usable gradient.*

<!-- viz: shortcut -->

### 4.5 · Connecting attention and linear layers in a transformer block

A **transformer block** combines everything so far in two halves, each with the same pattern:
- **attention half:** layer norm, multi-head causal attention, dropout, then add the shortcut from the block's input;
- **feed-forward half:** layer norm, feed-forward network, dropout, then add the shortcut from the middle.

Normalizing *before* each sub-layer is called **Pre-LayerNorm**. The original transformer normalized after (Post-LayerNorm), which tends to train worse.

The block keeps the shape it receives, (2, 4, 768) in and (2, 4, 768) out. That is what lets twelve of them stack.

### 4.6 · Coding the GPT model

`GPTModel` assembles the full network:
1. a token embedding (50,257 × 768) plus a position embedding (1,024 × 768);
2. dropout;
3. twelve transformer blocks;
4. a final layer norm;
5. a linear **output head** that maps each 768-number vector to 50,257 logits.

It has **163,009,536** parameters. OpenAI's GPT-2 reports 124 million because it uses **weight tying**: the output head reuses the token embedding matrix. Removing the head's 38,597,376 weights gives 124,412,160. The book keeps the two separate, because in the author's experience separate layers train better.

The parameters are spread like this:
- each block holds 2,360,064 in attention and 4,722,432 in the feed-forward network, so the feed-forward networks hold about two thirds of the blocks' weights;
- stored as 32-bit floats, the whole model takes 621.83 MB.

The larger GPT-2 models only change the numbers:

| Model | Vector size | Layers | Heads |
|---|---|---|---|
| GPT-2 medium | 1,024 | 24 | 16 |
| GPT-2 large | 1,280 | 36 | 20 |
| GPT-2 XL | 1,600 | 48 | 25 |

![Where the parameters of GPT-2 small live](../../figures/ch4_param_breakdown.png)

*The token embedding and the untied output head hold about 38.6 million parameters each. The twelve blocks hold about 85 million, mostly in their feed-forward networks, and the position embedding under 1 million.*

### 4.7 · Generating text

The model predicts one token at a time. `generate_text_simple` repeats four steps:
1. run the model on the text so far;
2. keep only the logits of the *last* position, the prediction for the next token;
3. pick the highest-scoring token (greedy decoding: `argmax`);
4. append it and go again.

If the text grows longer than the context length, only the most recent 1,024 tokens are kept. Applying softmax before `argmax` would not change the choice, since the largest logit is also the largest probability.

The test prompt "Hello, I am" is the four token IDs 15496, 11, 314 and 716. The untrained model adds six tokens and produces "Hello, I am Featureiman Byeswickattribute argue". The machinery works; the weights are still random. Before generating, `model.eval()` switches dropout off.

![Generating text one token at a time](../../figures/ch4_generation.gif)

*Each step runs the model, takes the last position's logits, appends the most likely token, and feeds the longer text back in.*

## The chapter in one picture

```mermaid
flowchart LR
  a["Token IDs"] --> b["Token + position embeddings"] --> c["12 × transformer block"] --> d["Final layer norm"] --> e["Output head: 50,257 logits"] --> f["Last position → next token"]
```

## Numbers to remember

| Number | What it is |
|---|---|
| 50,257 · 1,024 · 768 · 12 · 12 | vocabulary, context, vector size, heads, layers of GPT-2 small |
| 768 → 3,072 → 768 | the feed-forward network, four times wider in the middle |
| 163,009,536 | parameters in the book's `GPTModel` |
| 124,412,160 | parameters with weight tying, as OpenAI counts GPT-2 small |
| 38,597,376 | weights in the output head |
| 621.83 MB | memory for the weights in 32-bit floats |
| about 0.0002 and 0.22 | first-layer gradient without and with shortcut connections |

## Easy to get wrong

- **The 124M and 163M models are the same architecture.** The difference is only whether the output head shares the token embedding.
- **Layer norm works across a token's features, not across the batch.** That is the difference from batch normalization.
- **The biased variance (divide by n) is deliberate.** It matches GPT-2's original code and its pretrained weights.
- **Only the last position's logits predict the next token.** The other positions predict tokens you already have.
- **A shortcut is an addition, not a concatenation.** It is also why every sub-layer must keep the vector size.
- **Pre-LayerNorm puts the norm before attention and before the feed-forward network,** not after them.
- **Generating with dropout still on** (`model.train()`) gives a different text on every run.

## Check yourself

<details><summary>Why does the transformer block keep the shape of its input?</summary>

So the shortcut can add input and output, and so blocks can be stacked: the output of one is the input of the next.

</details>

<details><summary>What problem do shortcut connections solve, and how?</summary>

The vanishing gradient: in deep networks the gradient shrinks at every layer on the way back. Adding each layer's input to its output gives the gradient a direct path through the network.

</details>

<details><summary>Why is GPT-2 "124M" when the book's model has 163 million parameters?</summary>

Weight tying. GPT-2's output head reuses the token embedding matrix, so the head's 38,597,376 weights are not counted twice: 163,009,536 − 38,597,376 = 124,412,160.

</details>

<details><summary>Why does GELU often work better than ReLU?</summary>

It is smooth, and it lets small negative values through instead of cutting them to zero, so neurons with negative inputs keep getting a gradient.

</details>

<details><summary>The model outputs logits of shape (1, 4, 50257) for "Hello, I am". Which part gives the next token?</summary>

The last position, `logits[:, -1, :]`: 50,257 scores. With greedy decoding, the next token is the `argmax` of those scores.

</details>

## Go further

- **Run it:** [notebook 04_gpt_model](../../notebooks/04_gpt_model.ipynb) builds every part, counts the parameters and generates the first text.
- **Play with it:** the sizes and shapes explorer on the [study site](https://rouaaguesmi1.github.io/undrestanding-llms/#sizes).
- **Watch:** Andrej Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).
- **Try:** [LLM Visualization](https://bbycroft.net/llm), a 3D walk through every matrix of a small GPT.
- **Next:** [Chapter 5 · Pretraining on unlabeled data](5-pretraining.md)
