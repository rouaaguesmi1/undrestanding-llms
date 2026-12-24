# Chapter 2 · Working with text data

> **In one sentence:** A GPT cannot read letters, so this chapter turns text into tokens, tokens into ID numbers, the ID stream into input–target pairs shifted by one token, and finally every token and every position into a trainable vector.

| Before | This chapter | Next |
|---|---|---|
| [Chapter 1](1-understanding-llms.md) explained that an LLM learns by predicting the next token. | Build the whole input pipeline: tokenizers, vocabularies, special tokens, byte pair encoding, a sliding-window dataset and embedding layers. | [Chapter 3](3-attention.md) lets those vectors look at each other: attention. |

## The story of the chapter

### 2.1 · Understanding word embeddings

A neural network computes with numbers, so every word must become a vector, a list of numbers called an **embedding**. A good embedding places words used in similar ways close together, so "cat" ends up nearer "dog" than "banana".

Word2Vec was an early, famous way to learn such vectors: it trains a small network to guess a word from its neighbours, or the neighbours from the word. LLMs instead learn their own embeddings during training, tuned to their task. The size of the vectors grows with the model: 768 numbers per token for the smallest GPT-2, 12,288 for the largest GPT-3.

The rest of the chapter builds the pipeline that produces these vectors.

![From text to the vectors a GPT actually reads](../../figures/ch2_text_pipeline.png)

*Raw text, then tokens, then token IDs, then embedding vectors: the four steps of this chapter, on the sentence the book keeps reusing.*

### 2.2 · Tokenizing text

The book's training text is *The Verdict*, a short story by Edith Wharton that is in the public domain: 20,479 characters.

The first tokenizer is a regular expression that splits on spaces and punctuation and keeps each punctuation mark, including the double dash `--`, as its own token. After the empty strings and the spaces are removed, the story becomes **4,690 tokens**. Dropping the spaces saves memory here; for text where spacing matters, such as Python code, you would keep them.

### 2.3 · Converting tokens into token IDs

Next comes a **vocabulary**: every unique token, sorted, numbered from 0. The story has 1,130 unique tokens.

`SimpleTokenizerV1` uses the vocabulary in both directions:
- `encode` turns text into a list of IDs;
- `decode` turns IDs back into text, and removes the spaces it would otherwise put before punctuation.

It fails on the first word it has never seen: "Hello" is not in the story, so encoding it raises a `KeyError`. A tokenizer built from one short story cannot handle the rest of the language.

### 2.4 · Adding special context tokens

Two special tokens fix the two gaps, bringing the vocabulary to **1,132**:
- `<|unk|>` stands in for any unknown word, so `SimpleTokenizerV2` never crashes;
- `<|endoftext|>` marks the boundary between unrelated documents when many are joined into one long training text. The model learns that what follows it starts something new.

Other models use other special tokens, such as `[BOS]` for "beginning of sequence", `[EOS]` for "end of sequence" and `[PAD]` for padding. GPT uses only `<|endoftext|>`, which also serves as padding later in the book. It never needs `<|unk|>`, for the reason in the next section.

### 2.5 · Byte pair encoding

GPT-2's real tokenizer uses **byte pair encoding** (BPE), available through OpenAI's `tiktoken` library. BPE starts from single characters and repeatedly merges the most frequent pair of neighbouring pieces into a new piece. Common words therefore end up as one token; rare words are spelled from several pieces.

Because every piece can fall back to single characters, there is no such thing as an unknown word. A made-up word such as "someunknownPlace", or the book's nonsense "Akwirw ier", simply breaks into smaller known pieces. GPT-2's vocabulary has **50,257** tokens, and `<|endoftext|>` is the last one, ID 50256.

![Byte pair encoding, merge by merge](../../figures/ch2_bpe_merges.gif)

*BPE learns its vocabulary by merging the most frequent pair, again and again: characters become pieces, and pieces become whole words.*

### 2.6 · Data sampling with a sliding window

Encoded with BPE, the story becomes **5,145 tokens**. Training needs pairs of an input and a target:
- the **input** is a window of tokens;
- the **target** is the same window shifted one token to the right.

Each position therefore teaches one prediction. With a window of 4, the input `[290, 4920, 2241, 287]` has the target `[4920, 2241, 287, 257]`, which holds four lessons: after 290 comes 4920, after 290 and 4920 comes 2241, and so on. One window holds as many training examples as it has tokens.

`GPTDatasetV1` slides this window along the whole text and wraps the result in a PyTorch `DataLoader` that serves batches. Two settings control it:
- **`max_length`** is the window size;
- **`stride`** is how far the window moves each time. A stride of 1 makes heavily overlapping windows. A stride equal to the window size uses every token exactly once with no overlap, and the book prefers it because overlap can encourage overfitting.

With a window of 4 and a stride of 1, the first batch is the input `[40, 367, 2885, 1464]` and the target `[367, 2885, 1464, 1807]`.

![A sliding window over the token IDs](../../figures/ch2_sliding_window.gif)

*Each window is an input; its target is the same window moved one token to the right. The stride decides how far the window jumps each time.*

### 2.7 · Creating token embeddings

An embedding layer, `torch.nn.Embedding`, is a lookup table with one row per token ID and one column per vector dimension. The rows start as small random numbers and are trained with the rest of the model.

The book's tiny example has a vocabulary of 6 and vectors of 3 numbers (seed 123). Looking up the IDs 2, 3, 5 and 1 just copies rows 2, 3, 5 and 1 of the table. It gives the same result as multiplying a one-hot vector by a weight matrix, only far cheaper.

![An embedding layer is a lookup table](../../figures/ch2_embedding_lookup.png)

*Each token ID selects one row of the weight matrix. The rows are parameters: training adjusts them like any other weight.*

<!-- viz: embed -->

### 2.8 · Encoding word positions

The embedding of a token is the same wherever it appears, and attention by itself has no sense of order: shuffle the words and it computes the same things. The model needs position information, so a second embedding table gets one row per *position*, 0, 1, 2 and so on up to the context length. Its row is added to each token's vector.

There are two common designs:
- **absolute** position embeddings encode "this is position 7";
- **relative** ones encode "these two tokens are 3 apart".

GPT-2 uses absolute position embeddings, learned during training like the token embeddings.

The book's shapes, with 256-number vectors: a batch of 8 windows of 4 tokens gives token embeddings of shape (8, 4, 256). The position table gives (4, 256), which PyTorch adds to every window in the batch. The result, still (8, 4, 256), is what the model actually reads.

## The chapter in one picture

```mermaid
flowchart LR
  a["Raw text"] --> b["Tokens (BPE)"] --> c["Token IDs"] --> d["Windows: input and target shifted by one"] --> e["Token embedding + position embedding"] --> f["Input vectors for the GPT"]
```

## Numbers to remember

| Number | What it is |
|---|---|
| 20,479 | characters in *The Verdict* |
| 4,690 | tokens from the simple regular-expression tokenizer |
| 1,130 and 1,132 | the story's vocabulary, before and after adding `<\|unk\|>` and `<\|endoftext\|>` |
| 50,257 | tokens in GPT-2's BPE vocabulary; `<\|endoftext\|>` is ID 50256 |
| 5,145 | BPE tokens in the story |
| 768 and 12,288 | embedding sizes of the smallest GPT-2 and of GPT-3 |
| (8, 4, 256) | batch × tokens × embedding size in the book's example |

## Easy to get wrong

- **The target is not a separate label.** It is the input shifted by one token, so every position is a training example.
- **Stride is not window length.** A small stride makes overlapping windows and more, but repetitive, examples.
- **An embedding is not a fixed dictionary.** Its rows are weights that change during training.
- **Position embeddings are added, not concatenated.** The vector size stays the same.
- **A word is not always one token.** BPE splits rare words, and the leading space is part of the token: " the" and "the" are different tokens.
- **A tokenizer built from your own text fails on new words.** BPE avoids that by falling back to smaller pieces, down to single characters.

## Check yourself

<details><summary>Why does a window of 4 tokens give 4 training examples rather than 1?</summary>

Each position predicts the token after it: token 1 predicts token 2, tokens 1–2 predict token 3, and so on, all in the same pass.

</details>

<details><summary>Why does GPT-2 never need an <code>&lt;|unk|&gt;</code> token?</summary>

BPE can spell any word from smaller pieces, down to single characters, so no word is ever unknown.

</details>

<details><summary>What does <code>&lt;|endoftext|&gt;</code> do in pretraining?</summary>

It separates unrelated documents joined into one training text, so the model learns that what follows starts something new. Later chapters also use it as padding.

</details>

<details><summary>Why is a position embedding needed at all?</summary>

The token embedding is the same wherever a token appears, and attention by itself ignores order. Adding a vector per position lets the model tell "dog bites man" from "man bites dog".

</details>

<details><summary>Token embeddings (8, 4, 256) plus position embeddings (4, 256): what shape comes out, and why does the addition work?</summary>

(8, 4, 256). PyTorch broadcasts the (4, 256) table over the batch dimension, so every window gets the same position vectors.

</details>

## Go further

- **Run it:** [notebook 02_working_with_text](../../notebooks/02_working_with_text.ipynb) builds both tokenizers, BPE, the dataset and the embeddings.
- **Play with it:** the sliding window and BPE demos on the [study site](https://rouaaguesmi1.github.io/undrestanding-llms/#text).
- **Watch:** Andrej Karpathy, [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE).
- **Try:** [tiktokenizer](https://tiktokenizer.vercel.app/) shows how any text splits into GPT tokens.
- **Next:** [Chapter 3 · Coding attention mechanisms](3-attention.md)
