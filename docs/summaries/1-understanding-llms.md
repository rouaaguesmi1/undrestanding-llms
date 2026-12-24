# Chapter 1 · Understanding large language models

> **In one sentence:** An LLM is a deep neural network trained to predict the next word on a huge amount of text: pretraining it once gives a general model, cheap fine-tuning then turns it into a classifier or an assistant, and the book builds one in three stages.

| Before | This chapter | Next |
|---|---|---|
| [Appendix A](A-pytorch.md) if PyTorch is new to you; otherwise nothing. | What an LLM is and what it is used for, how it is trained, the transformer it is built on, and the book's plan. No code yet. | [Chapter 2](2-working-with-text.md) turns raw text into the numbers an LLM reads. |

## The story of the chapter

### 1.1 · What an LLM is

A large language model is a neural network that reads text and predicts what comes next:
- **"Language model"** because it assigns probabilities to words, given the words before them.
- **"Large"** because of its size: billions of parameters, trained on hundreds of billions of words.

The training task sounds almost too simple: guess the next word, over and over. To guess well across that much text, the model has to absorb grammar, facts, style and context, and this is where its abilities come from.

LLMs sit at the bottom of a nested family:
- **artificial intelligence** is the whole field;
- **machine learning** is the part that learns from data instead of following hand-written rules;
- **deep learning** is the part of machine learning that uses neural networks with many layers;
- **LLMs** are deep networks trained on text. Because they create text, they are also *generative AI*.

Older language software had a separate model for each task, often with hand-picked features (word counts, keyword lists). An LLM learns its own features and handles many tasks with one model.

![LLMs inside deep learning, inside machine learning, inside AI](../../figures/ch1_ai_hierarchy.png)

*Each field contains the next: LLMs are one application of deep learning.*

### 1.2 · What LLMs are used for

Common uses:
- translation;
- summarising and writing text;
- answering questions and chatting, as ChatGPT does;
- writing code;
- searching or explaining knowledge in specialised fields such as medicine or law.

General models are not always the best choice. The chapter gives three reasons to build your own:
- **Better results on one domain.** BloombergGPT, specialised for finance, and models tailored to medical questions do better in their field than general models.
- **Privacy.** Sensitive data never has to leave the company.
- **Smaller models that run on a laptop or a phone.** They answer faster and cost less, and the owner decides when to update them.

Knowing how to build one is what makes this possible.

### 1.3 · Stages: pretraining, then fine-tuning

Building an LLM happens in two stages.

**Pretraining** runs next-word prediction over a huge amount of raw, unlabelled text. No one has to label anything: the next word in the text is the answer to learn. This is *self-supervised* learning. The result is a **base model**, or *foundation model*, such as GPT-3. It can already complete text, and it can do a new task from a few examples placed in the prompt. Pretraining is expensive: GPT-3's is estimated at 4.6 million dollars of cloud computing.

**Fine-tuning** continues training the base model on a much smaller labelled dataset, which is cheap. There are two kinds, and the book does both:
- **classification fine-tuning:** texts with labels, for example "spam" or "not spam" (chapter 6);
- **instruction fine-tuning:** pairs of instructions and good answers, to make an assistant (chapter 7).

### 1.4 · The transformer architecture

Almost every LLM is built on the **transformer**, introduced in the 2017 paper "Attention Is All You Need" to translate between languages. The original has two halves:
- an **encoder** reads the input sentence and turns it into vectors that capture its meaning in context;
- a **decoder** produces the translation one word at a time, looking at the encoder's vectors and at the words it has already written.

The key mechanism in both is **self-attention**: each word weighs every other word to decide what it means in this sentence. Chapter 3 builds it.

Two famous families each kept one half:
- **BERT** keeps the encoder. It is trained to fill in masked (hidden) words, which makes it good at understanding tasks such as classifying documents.
- **GPT** keeps the decoder. It is trained to predict the next word, which makes it good at writing text.

GPT models can also do tasks they were never explicitly trained for. *Zero-shot* means from the instruction alone; *few-shot* means from a handful of examples in the prompt.

![One architecture, three families](../../figures/ch1_transformer_family.png)

*The original transformer has an encoder and a decoder. BERT kept the encoder, for understanding; GPT kept the decoder, for writing.*

### 1.5 · Utilizing large datasets

GPT-3 was trained on a mix of five sources:
- **CommonCrawl:** a filtered copy of the web, 410 billion tokens, about 570 GB on its own;
- **WebText2:** 19 billion tokens;
- **Books1:** 12 billion;
- **Books2:** 55 billion;
- **Wikipedia:** 3 billion.

A *token* is a word or a piece of a word; chapter 2 explains how text is cut into them. Together the sources hold 499 billion tokens, but training used 300 billion. The mix was weighted rather than proportional: smaller, higher-quality sources such as Wikipedia were sampled more often than their size alone would give.

OpenAI did not publish this data. Dolma, an open corpus of three trillion tokens, is a public alternative, though such collections can contain copyrighted work. Later models such as Meta's LLaMA added other sources, such as research papers and programming questions and answers.

![GPT-3's training data](../../figures/ch1_gpt3_data.png)

*Left: the tokens in each source. Right: each source's share of the 300 billion training tokens. Wikipedia was seen about 3.4 times over, while most of the web was seen less than once.*

<!-- viz: datamix -->

### 1.6 · A closer look at the GPT architecture

GPT is a decoder-only transformer, and it is **autoregressive**:
1. it predicts one word;
2. it appends that word to the text;
3. it reads the longer text to predict the following word, and so on.

GPT-3 stacks 96 transformer layers and has 175 billion parameters. The first GPT appeared in 2018, in the paper "Improving Language Understanding by Generative Pre-Training". Since then, the architecture has mostly grown in size rather than changed in kind.

Next-word training also produced a surprise: GPT models can translate, although nobody trained them on translation. Abilities that appear without being taught are called **emergent behaviour**. They come from seeing so much varied text.

### 1.7 · Building a large language model

The book follows the same path as real LLMs, at a size a laptop can handle.

- **Stage 1, build:**
  - prepare and sample the text data (chapter 2);
  - code the attention mechanism (chapter 3);
  - assemble the GPT architecture (chapter 4).
- **Stage 2, pretrain:** write the training loop, evaluate the model, and load OpenAI's pretrained GPT-2 weights to skip the expensive part (chapter 5).
- **Stage 3, fine-tune:**
  - into a spam classifier (chapter 6);
  - into an assistant that follows instructions (chapter 7).

## The chapter in one picture

```mermaid
flowchart LR
  a["Raw text, hundreds of billions of tokens"] --> b["Pretraining: predict the next word"] --> c["Base model"] --> d["Fine-tuning on labelled data"] --> e["Classifier or assistant"]
```

## Numbers to remember

| Number | What it is |
|---|---|
| 2017 | "Attention Is All You Need" introduces the transformer |
| 175 billion | parameters in GPT-3, in 96 transformer layers |
| 499 billion and 300 billion | tokens available to GPT-3, and tokens it was actually trained on |
| 410 billion and 60% | CommonCrawl's size, and its share of GPT-3's training mix |
| 4.6 million dollars | estimated cost of pretraining GPT-3 |
| 3 | the book's stages: build, pretrain, fine-tune |

## Easy to get wrong

- **"An LLM understands like a person."** It predicts likely continuations. Its abilities are real, but they come from statistics over text, not from experience of the world.
- **GPT and BERT are not rivals doing the same job.** One writes (decoder, next word); the other understands (encoder, masked words).
- **Pretraining and fine-tuning are not the same kind of step.** Pretraining is huge and needs no labels; fine-tuning is small and needs labelled examples.
- **A token is not a word.** Common words are one token; rare words split into several pieces.
- **The transformer was not invented for chatbots.** It was designed for translation; GPT kept only its decoder half.

## Check yourself

<details><summary>Why is next-word prediction called self-supervised?</summary>

Because the labels come from the text itself: the next word is the answer to predict, so no one has to annotate anything. That is what makes training on hundreds of billions of words possible.

</details>

<details><summary>Which half of the original transformer does GPT keep, and why does that suit writing text?</summary>

The decoder. It generates one token at a time and only looks at the tokens already written, which is exactly what continuing a text requires.

</details>

<details><summary>What is the difference between a base model and a fine-tuned model?</summary>

A base model is the result of pretraining: it completes text. A fine-tuned model has been trained further on labelled examples, so it does one job well, such as classifying messages or following instructions.

</details>

<details><summary>What is an emergent ability? Give the chapter's example.</summary>

An ability the model shows without being trained for it directly. GPT models can translate between languages even though they were only trained to predict the next word.

</details>

<details><summary>Give two reasons to build your own LLM instead of using a general one.</summary>

Better results in a specialised domain (BloombergGPT for finance), keeping sensitive data private, and running a small model on a laptop or a phone with lower cost and latency. Any two of these.

</details>

## Go further

- **Run it:** [notebook 01_understanding_llms](../../notebooks/01_understanding_llms.ipynb) introduces the field's vocabulary and takes a first look at GPT-2 through its tokenizer.
- **Watch:** 3Blue1Brown, [Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M).
- **Read:** [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) by Jay Alammar.
- **Next:** [Chapter 2 · Working with text data](2-working-with-text.md)
