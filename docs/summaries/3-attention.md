# Chapter 3 · Coding attention mechanisms

> **In one sentence:** Attention lets every token rebuild its vector as a weighted mix of the tokens it can see, with the weights computed from how well they match; the chapter builds it in four versions, from plain dot products to the multi-head causal attention inside GPT.

| Before | This chapter | Next |
|---|---|---|
| [Chapter 2](2-working-with-text.md) turned text into one vector per token, each knowing nothing about its neighbours. | Four versions of attention: simplified self-attention, trainable weights, causal masking with dropout, and multiple heads. | [Chapter 4](4-gpt-model.md) wraps attention in a transformer block and stacks the blocks into GPT. |

## The story of the chapter

### 3.1 · The problem with modeling long sequences

You cannot translate word by word, because languages order their words differently. Before transformers, translation used **recurrent neural networks** in an encoder–decoder pair:
1. the encoder read the sentence one word at a time and packed everything into a single hidden state;
2. the decoder wrote the translation from that one state.

For long sentences, that single state is a bottleneck. The decoder cannot go back to the input words, so early details get lost.

### 3.2 · Capturing data dependencies with attention mechanisms

In 2014, **Bahdanau attention** gave the decoder a way around the bottleneck. At each step it could look back at *all* the input words and decide how much each one matters right now. Three years later, the transformer kept attention and dropped the recurrent network altogether.

**Self-attention** is the version where the tokens of one sequence attend to each other. Every position works out how relevant every other position is, and uses that to build a better representation of itself.

### 3.3 · Self-attention without trainable weights

The book uses one six-word sentence, "Your journey starts with one step", with a made-up 3-number embedding per word. Take "journey" as the **query**, the word whose new vector we want:

1. **Scores.** Take the dot product of journey's vector with every word's vector, itself included. A large dot product means the two vectors point the same way. Journey's scores are 0.9544, 1.4950, 1.4754, 0.8434, 0.7070 and 1.0865.
2. **Weights.** Pass the scores through **softmax**: every weight becomes positive and they sum to 1. Journey's weights are 0.1385, 0.2379, 0.2333, 0.1240, 0.1082 and 0.1581, so it pays most attention to itself and to "starts".
3. **Context vector.** Add up all the word vectors, each multiplied by its weight. Journey's new vector is [0.4419, 0.6515, 0.5683].

To do every word at once, use matrices:
- the scores are `inputs @ inputs.T`, a 6 × 6 table;
- softmax runs along each row;
- the context vectors are the weights times the inputs.

![Self-attention and causal attention as heat maps](../../figures/ch3_attention_heatmaps.png)

*Each row is a query, each column a word it can attend to, and each row sums to 1. Left: every word sees every word. Right: the causal version of section 3.5, where no word sees the words after it.*

<!-- viz: attnsteps -->

### 3.4 · Self-attention with trainable weights

Raw dot products of embeddings cannot learn anything. Real attention gives each token three different roles, each produced by its own trainable matrix:
- the **query** (x · W_q): what this token is looking for;
- the **key** (x · W_k): what this token offers to be matched against;
- the **value** (x · W_v): what this token passes on once it is chosen.

The names come from looking things up in a database: a query is matched against keys, and the matching items' values are returned. In the book's example the matrices are 3 × 2, so each vector shrinks from 3 to 2 numbers. Journey's query becomes [0.4306, 1.4551], and its score against itself becomes 1.8524.

The scores are then divided by **√d_k**, the square root of the key size, before softmax. With large vectors the dot products grow large, softmax puts nearly all the weight on one token, and the gradients become tiny. Scaling keeps training healthy, which is why the method is called *scaled dot-product attention*. Journey's context vector is now [0.3061, 0.8210].

The book packs this into a class twice:
- `SelfAttention_v1` stores the three matrices as `nn.Parameter`;
- `SelfAttention_v2` uses `nn.Linear` layers without bias. They do the same computation with a better starting initialisation, which is why the two classes give different numbers.

![Scaled dot-product attention for one token, with real numbers](../../figures/ch3_qkv_recipe.png)

*Journey's query is matched against every key, the scores are scaled and softmaxed, and the weights mix the values into journey's context vector.*

### 3.5 · Hiding future words with causal attention

A GPT learns to predict the next word, so it must not see the words that come after the current one. That would be copying the answer. A **causal mask** hides everything above the diagonal of the attention table: word 3 can attend to words 1, 2 and 3 only.

The efficient way to apply it is to set the hidden scores to minus infinity *before* softmax. Their weights then come out exactly zero, and the remaining weights in each row still sum to 1. The book first shows a longer route: softmax, zero the hidden weights, then divide each row by its new sum. Both give the same weights, and nothing leaks from the hidden words.

**Dropout** is added to the attention weights during training:
- a random share of the weights is set to zero;
- the survivors are scaled up to keep the total the same. With a rate of 0.5, they are doubled.

This keeps the model from relying on a few connections. GPT models use rates of 0.1 or 0.2, and dropout is switched off when the model is used.

`CausalAttention` puts it all together and handles batches. A batch of two six-token inputs gives an output of shape (2, 6, 2). The mask is stored with `register_buffer`, so it moves to the GPU with the model but is never trained.

![The causal mask, step by step](../../figures/ch3_causal_mask.gif)

*Scores above the diagonal become minus infinity, so after softmax each word's weights cover only itself and the words before it.*

### 3.6 · Extending single-head attention to multi-head attention

One attention can only follow one kind of relationship at a time. **Multi-head attention** runs several in parallel, each with its own query, key and value matrices, and joins their outputs. One head might follow grammar while another follows meaning.

The book builds it twice:
- **`MultiHeadAttentionWrapper`** simply stacks several `CausalAttention` modules and concatenates their outputs. Two heads of size 2 give (2, 6, 4).
- **`MultiHeadAttention`** is the efficient version GPT uses. It makes *one* big query matrix, one key matrix and one value matrix, then cuts each result into slices, one per head, with `.view` and `.transpose`. All the heads are computed in a single batched matrix multiplication; afterwards the slices are joined back together and passed through a final linear layer, `out_proj`, that mixes the heads.

GPT-2 small has 12 heads of 64 numbers each, 768 in total. The largest GPT-2 has 25 heads and 1,600 numbers.

![Multi-head attention: one big projection, cut into 12 slices](../../figures/ch3_multihead_split.png)

*Multi-head attention does not build 12 separate layers. It computes one large projection and splits it, so every head runs in the same matrix multiplication.*

## The chapter in one picture

```mermaid
flowchart LR
  a["Token vectors"] --> b["Queries, keys, values"] --> c["Scores: query · key, ÷ √d_k"] --> d["Causal mask, softmax, dropout"] --> e["Weights × values"] --> f["Heads joined, out_proj"] --> g["Context vectors"]
```

## Numbers to remember

| Number | What it is |
|---|---|
| 2014 and 2017 | Bahdanau attention for RNNs; the transformer drops the RNN |
| [0.4419, 0.6515, 0.5683] | journey's context vector, no trainable weights |
| [0.3061, 0.8210] | journey's context vector with trainable weights and √d_k scaling |
| 0.1 or 0.2 | dropout rates used in GPT models |
| 12 × 64 = 768 | heads × head size in GPT-2 small |
| 25 heads, 1,600 | the largest GPT-2 |

## Easy to get wrong

- **The mask goes on before softmax**, as minus infinity. Zeroing the weights after softmax needs another normalisation to make each row sum to 1 again.
- **Dividing by √d_k is not optional.** Without it, large models attend to one token at a time and train badly.
- **Softmax runs along the last dimension** (`dim=-1`): each query's weights sum to 1, not each key's.
- **Multi-head attention does not mean bigger vectors.** The model size is split across the heads, 768 = 12 × 64, so adding heads does not add width.
- **`.view` after `.transpose` needs `.contiguous()`**, because the transpose leaves the numbers out of order in memory.
- **Dropout is for training only.** Forgetting `model.eval()` keeps it on when you use the model.

## Check yourself

<details><summary>What do the query, the key and the value each do?</summary>

The query is what a token looks for, the key is what it offers to be matched against, and the value is the content it passes on. Scores come from queries times keys; the output is a weighted sum of values.

</details>

<details><summary>Why divide the scores by √d_k?</summary>

Dot products grow with the vector size. Large scores make softmax put almost all the weight on one token, and the gradients become tiny. Dividing by √d_k keeps the scores in a range where softmax stays soft.

</details>

<details><summary>Why fill masked scores with minus infinity instead of zero?</summary>

Because e to the minus infinity is exactly 0, so masked words get zero weight after softmax. A score of zero would still get a positive weight, since e⁰ = 1.

</details>

<details><summary>Why does GPT need a causal mask at all?</summary>

It is trained to predict the next token at every position. If a position could see the tokens after it, it could simply copy the answer and learn nothing.

</details>

<details><summary>With <code>d_out = 768</code> and 12 heads, what is the shape of the attention scores for a batch of 2 windows of 4 tokens?</summary>

(2, 12, 4, 4): batch, heads, queries, keys. Each head has its own 4 × 4 table, and each head's vectors have 768 ÷ 12 = 64 numbers.

</details>

## Go further

- **Run it:** [notebook 03_attention](../../notebooks/03_attention.ipynb) builds all four versions and checks them against the book's numbers.
- **Play with it:** the attention explorer on the [study site](https://rouaaguesmi1.github.io/undrestanding-llms/#attention).
- **Watch:** 3Blue1Brown, [Attention in transformers, step by step](https://www.youtube.com/watch?v=eMlx5fFNoYc).
- **Try:** [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) shows attention inside a real GPT-2.
- **Next:** [Chapter 4 · Implementing a GPT model](4-gpt-model.md)
