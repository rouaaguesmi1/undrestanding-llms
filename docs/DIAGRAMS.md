# Diagrams: the book as maps

These diagrams are written in Mermaid, so GitHub draws them directly from the text. The rendered figures and
GIFs (with real numbers from the code) are in [`../figures`](../figures); these maps show how the pieces
connect.

## 1 · The whole book as one pipeline

```mermaid
flowchart LR
    subgraph S1["Stage 1 · Build"]
        A["Ch 2<br/>text → token IDs<br/>→ embeddings"] --> B["Ch 3<br/>attention"] --> C["Ch 4<br/>GPT model"]
    end
    subgraph S2["Stage 2 · Pretrain"]
        D["Ch 5<br/>training loop, loss,<br/>decoding, GPT-2 weights"]
        DD["App D<br/>warmup, cosine,<br/>clipping"]
    end
    subgraph S3["Stage 3 · Fine-tune"]
        E["Ch 6<br/>spam classifier"]
        F["Ch 7<br/>instruction follower"]
        EE["App E<br/>LoRA"]
    end
    C --> D
    DD -.upgrades.-> D
    D --> E
    D --> F
    EE -.cheaper training.-> E
    EE -.-> F
    P["App A<br/>PyTorch"] -.foundation.-> S1
```

## 2 · What each chapter needs from the others

```mermaid
flowchart TD
    A[App A · PyTorch] --> C2[Ch 2 · Text data]
    C2 --> C3[Ch 3 · Attention]
    C3 --> C4[Ch 4 · GPT model]
    C4 --> C5[Ch 5 · Pretraining]
    C2 -->|sliding-window loader| C5
    C5 -->|load GPT-2 weights| C6[Ch 6 · Classification]
    C5 -->|load GPT-2 weights| C7[Ch 7 · Instructions]
    C5 --> D[App D · Training extras]
    C6 --> E[App E · LoRA]
    E -.exercise 7.4.-> C7
```

## 3 · Inside GPTModel (GPT-2 small)

```mermaid
flowchart TD
    I["token IDs (b, n)"] --> TE["token embedding<br/>50257 × 768"]
    I --> PE["positional embedding<br/>1024 × 768"]
    TE --> ADD(("+"))
    PE --> ADD
    ADD --> DR[dropout]
    DR --> BLK["12 × transformer block<br/>(b, n, 768) → (b, n, 768)"]
    BLK --> FN[final LayerNorm]
    FN --> OH["output head<br/>768 → 50257"]
    OH --> L["logits (b, n, 50257)"]
    L --> G{use}
    G -->|"last position, pick a token"| GEN[generate text]
    G -->|"all positions vs targets"| LOSS[cross-entropy loss]
```

## 4 · Inside one transformer block

```mermaid
flowchart TD
    X["x (b, n, 768)"] --> N1[LayerNorm 1]
    N1 --> ATT["masked multi-head attention<br/>12 heads × 64"]
    ATT --> D1[dropout]
    D1 --> A1(("+"))
    X -->|shortcut| A1
    A1 --> N2[LayerNorm 2]
    N2 --> FF["feed-forward<br/>768 → 3072 → GELU → 768"]
    FF --> D2[dropout]
    D2 --> A2(("+"))
    A1 -->|shortcut| A2
    A2 --> Y["x (b, n, 768)"]
```

## 5 · Multi-head attention, step by step

```mermaid
flowchart LR
    X["x<br/>(b, n, 768)"] --> Q["W_query"] & K["W_key"] & V["W_value"]
    Q --> SQ["view + transpose<br/>(b, 12, n, 64)"]
    K --> SK["view + transpose<br/>(b, 12, n, 64)"]
    V --> SV["view + transpose<br/>(b, 12, n, 64)"]
    SQ --> S["scores = Q Kᵀ<br/>(b, 12, n, n)"]
    SK --> S
    S --> M["mask future with −∞<br/>÷ √64, softmax, dropout"]
    M --> C["weights · V<br/>(b, 12, n, 64)"]
    SV --> C
    C --> J["transpose + view<br/>(b, n, 768)"]
    J --> O["out_proj<br/>(b, n, 768)"]
```

## 6 · One training step

```mermaid
sequenceDiagram
    participant DL as DataLoader
    participant M as GPTModel
    participant L as cross_entropy
    participant O as AdamW
    DL->>M: input batch (2, 256)
    M->>L: logits (2, 256, 50257)
    DL->>L: target batch (2, 256), inputs shifted by 1
    L->>L: loss = mean −log p(correct token)
    Note over M,L: optimizer.zero_grad() first, then loss.backward() fills .grad
    L-->>M: gradients
    M->>O: parameters with .grad
    O->>M: update weights (optimizer.step())
    Note over DL,O: every eval_freq steps: train/val loss on a few batches, generate a sample
```

## 7 · The generation loop

```mermaid
flowchart TD
    S["prompt IDs"] --> C["keep the last context_length tokens"]
    C --> R["run the model"]
    R --> LL["logits of the last position"]
    LL --> TK{"top_k?"}
    TK -->|yes| F["keep the k largest, others −∞"]
    TK -->|no| T
    F --> T{"temperature > 0?"}
    T -->|yes| SM["softmax(logits / T), sample"]
    T -->|no| AM["argmax (greedy)"]
    SM --> E{"end token?"}
    AM --> E
    E -->|yes| STOP[stop]
    E -->|no| AP["append the token"]
    AP --> N{"enough tokens?"}
    N -->|no| C
    N -->|yes| STOP
```

## 8 · Which kind of fine-tuning?

```mermaid
flowchart TD
    Q{"What should the model output?"}
    Q -->|"one of a few labels"| CL["Classification fine-tuning (ch 6)<br/>new 768 → classes head,<br/>use the last token"]
    Q -->|"free text that follows instructions"| IN["Instruction fine-tuning (ch 7)<br/>prompt template + collate with −100"]
    CL --> W{"How many weights to train?"}
    IN --> W
    W -->|"few: fast, little memory"| LB["last block + final norm + head (ch 6)"]
    W -->|"tiny adapters, good quality"| LO["LoRA, ~2% of weights (app E)"]
    W -->|"everything: best quality, most memory"| ALL["full fine-tuning (ch 7, exercise 6.2)"]
```

## 9 · Preparing an instruction batch

```mermaid
flowchart LR
    E["{instruction, input, output}"] --> P["Alpaca template<br/>### Instruction / ### Input / ### Response"]
    P --> T["tokenize"]
    T --> B["batch of token lists<br/>(different lengths)"]
    B --> PAD["append one 50256,<br/>pad to the batch's longest"]
    PAD --> SH["inputs = all but last<br/>targets = all but first"]
    SH --> IG["targets: padding after the first 50256 → −100"]
    IG --> OUT["inputs, targets (b, L)"]
```

## 10 · Mind map

```mermaid
mindmap
  root((Build an LLM from scratch))
    Data
      tokenization
      BPE 50257
      sliding window
      embeddings + positions
    Attention
      query key value
      scale by √d_k
      causal mask
      multi-head
    Architecture
      LayerNorm
      GELU feed-forward
      shortcuts
      12 blocks
      124M parameters
    Pretraining
      cross-entropy
      perplexity
      temperature
      top-k
      GPT-2 weights
    Fine-tuning
      classification head
      last token
      instruction template
      ignore index −100
      LLM judge
    Extras
      warmup
      cosine decay
      gradient clipping
      LoRA
```
