# Beyond the book · What changed after GPT-2

> **In one sentence:** Open models of 2024–2026 keep the skeleton the book builds (embeddings, a stack of pre-norm attention and feed-forward blocks, a next-token head) and swap almost every part inside it for a cheaper or stronger version.

| Before | This stop | Next |
|---|---|---|
| The whole book: [chapters 1–7](1-understanding-llms.md) and [appendices D–E](D-training-loop.md). | The main changes since GPT-2, each one a short edit to the book's code. | The author's second book, *Build a Reasoning Model (From Scratch)*. |

This stop is not a chapter of the book. It summarises [section 8 of PAPER.md](../PAPER.md#8-what-changed-after-gpt-2), which has the full comparison table and sources.

## The story

### X.1 · Positions: rotary embeddings (RoPE)

GPT-2 learns one vector per position, which caps it at 1,024 tokens. Most newer models use **RoPE** instead. RoPE rotates each query and key by an angle that depends on its position, so the dot product of two tokens depends on how far apart they are, a relative position. With scaling tricks such as YaRN, RoPE extends to much longer contexts.

### X.2 · Normalization: RMSNorm

**RMSNorm** is layer normalization without subtracting the mean and without the shift: it only divides by the root mean square. It is cheaper and trains just as stably. Several models (Qwen3, OLMo 2, Gemma 3) also normalise the queries and keys inside attention.

### X.3 · Feed-forward: SwiGLU

The GELU network of chapter 4 becomes **SwiGLU**: a gated network with three matrices instead of two. One path computes values, a second decides how much of each value passes, and a third projects the result back. For the same compute it gives better results.

### X.4 · Attention that needs less memory

When a model generates, it keeps every past token's keys and values in memory, the **KV cache**. For long contexts, that cache is what runs out first. Most attention changes shrink it:
- **grouped-query attention:** several query heads share one set of keys and values;
- **multi-head latent attention** (MLA, from DeepSeek): keys and values are compressed into a smaller vector;
- **sliding-window attention:** some layers only look at recent tokens. Mistral 7B uses it; Gemma 3 and gpt-oss mix such layers with full-attention ones;
- **linear attention:** some layers are replaced by cheaper variants such as Gated DeltaNet in Qwen3-Next.

### X.5 · Mixture of experts

Instead of one feed-forward network per block, a **mixture of experts** has many, and a small router sends each token to a few of them. The model gets many more parameters while each token costs about the same to compute. Mixtral, DeepSeek-V3, Qwen3 and gpt-oss use it.

### X.6 · Vocabulary, context and data

Many numbers have grown:
- **vocabularies:** from 50,257 tokens to about 128k (Llama 3), 152k (Qwen) and 262k (Gemma 3), so text needs fewer tokens and more languages are covered well;
- **contexts:** from 1,024 tokens to between 32k and 128k or more;
- **training data:** from GPT-3's 300 billion tokens to over 15 trillion for Llama 3.

Small models are now trained far past the "Chinchilla" balance of about 20 tokens per parameter. More training costs more once, but gives a better model that is cheap to run.

### X.7 · Post-training

Chapter 7's instruction tuning is now only the first step:
- **preference tuning** with RLHF or DPO pushes the model towards answers people prefer;
- **reinforcement learning with verifiable rewards,** such as checked maths answers or passing code tests, trains **reasoning models** like DeepSeek-R1 to work through problems step by step.

### X.8 · Faster generation

Three changes speed up generation:
- a **KV cache** keeps the past tokens' keys and values instead of recomputing them for every new token;
- **FlashAttention** computes attention in small tiles that fit in fast GPU memory;
- **quantised weights,** stored in 8 or 4 bits instead of 16 or 32, shrink the memory a model needs.

## The stop in one picture

```mermaid
flowchart LR
  a["GPT-2: learned positions, LayerNorm, GELU"] --> b["RoPE, RMSNorm, SwiGLU"] --> c["Grouped-query or latent attention, KV cache"] --> d["Mixture of experts"] --> e["Instruction + preference + reasoning training"]
```

## Numbers to remember

| Number | What it is |
|---|---|
| 1,024 → 32k–128k | context length, GPT-2 vs typical open models |
| 50,257 → 128k–262k | vocabulary size |
| 300 billion → 15 trillion+ | training tokens, GPT-3 vs Llama 3 |
| about 20 | tokens per parameter in the Chinchilla rule of thumb |
| 3 | matrices in a SwiGLU feed-forward network, against 2 in GPT-2 |

## Easy to get wrong

- **"Modern LLMs are a different architecture."** The skeleton is the same; the parts inside it changed.
- **A mixture of experts does not run every expert.** Each token uses only a few, which is the whole point.
- **The KV cache is not a training trick.** It speeds up generation; training processes whole sequences at once.
- **RoPE is not added to the embeddings like GPT-2's positions.** It rotates the queries and keys inside attention.

## Check yourself

<details><summary>What problem do grouped-query attention, latent attention and sliding windows all address?</summary>

The size of the KV cache, the memory that holds every past token's keys and values during generation. It is what limits long contexts.

</details>

<details><summary>How does RMSNorm differ from the book's LayerNorm?</summary>

It does not subtract the mean and has no shift: it only divides by the root mean square and multiplies by a trainable scale.

</details>

<details><summary>Why does a mixture of experts allow more parameters at the same cost per token?</summary>

A router sends each token to a few of the many expert networks, so only a small share of the parameters does work for any one token.

</details>

## Go further

- **Read:** Sebastian Raschka, [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison), and [section 8 of PAPER.md](../PAPER.md#8-what-changed-after-gpt-2).
- **Build:** [GPT to Llama](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/07_gpt_to_llama), one change at a time (repository bonus), then the [KV cache](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache).
- **Next book:** [Build a Reasoning Model (From Scratch)](https://github.com/rasbt/reasoning-from-scratch).
- **Back to the start:** [the list of summaries](README.md)
