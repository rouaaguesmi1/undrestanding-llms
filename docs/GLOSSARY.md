# Glossary

Every concept from the book in plain words, A to Z. Generated from `study/kb.py` by `scripts/build_study_assets.py`: edit the knowledge base, not this file.

Chapter tags: 1–7 = chapters, A/D/E = appendices, X = beyond the book. For a guided view of one concept, run `python study/search.py --explain <term>`.

[A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) · [T](#t) · [U](#u) · [V](#v) · [W](#w) · [Z](#z)

## A

**Absolute vs relative positions** · `2` · [02_working_with_text §8](../notebooks/02_working_with_text.ipynb)  
Encode 'which position' vs 'how far apart'. Absolute embeddings give every index its own vector (GPT-2). Relative schemes encode distances between tokens; most modern LLMs use RoPE, a relative scheme applied inside attention.
*See also:* Positional embedding, RoPE (rotary positional embeddings)

**AdamW** *(also: optimizer, Adam)* · `5` · [05_pretraining §4](../notebooks/05_pretraining.ipynb)  
Adam with decoupled weight decay: the standard optimizer for LLMs. Keeps running averages of each parameter's gradient (and squared gradient) to adapt the step size per parameter. Chapter 5: lr 0.0004, weight_decay 0.1.
*See also:* Weight decay, Saving the optimizer state

**AI ⊃ machine learning ⊃ deep learning ⊃ LLMs** · `1` · [01_understanding_llms §1](../notebooks/01_understanding_llms.ipynb)  
LLMs are deep learning models, a kind of machine learning, which is one approach to AI. Machine learning learns rules from data instead of hand-coding them; deep learning uses neural networks with many layers; LLMs are deep networks for text. Generative AI overlaps with all of them.
*See also:* Large language model (LLM)

**Appendix E results** · `E` · [09_lora §4](../notebooks/09_lora.ipynb)  
100.00% train, 96.64% validation, 98.00% test accuracy. Better than chapter 6's last-block fine-tuning (95.67% test) with 2.1% of the parameters trainable, but slower in the book's runs (12.10 minutes vs 5.65) because gradients flow through all 12 blocks.
*See also:* Chapter 6 results

**Attention scores** *(also: omega, ω)* · `3` · [03_attention §2](../notebooks/03_attention.ipynb)  
Raw relevance numbers: query · key for every pair of tokens. For n tokens this is an n × n matrix: inputs @ inputs.T without trainable weights, queries @ keys.T with them.
*See also:* Attention weights

**Attention weights** *(also: alpha, α)* · `3` · [03_attention §2](../notebooks/03_attention.ipynb)  
Softmax-normalized scores: how much each token attends to each other token. Each row sums to 1. In the book's example, 'journey' gives the largest weights to itself (0.2379) and 'starts' (0.2333).
*See also:* Context vector

**Autograd** *(also: backpropagation, backward, gradient)* · `A` · [00_pytorch_primer §2](../notebooks/00_pytorch_primer.ipynb)  
PyTorch's automatic differentiation: it computes gradients for you. Call loss.backward() and every tensor with requires_grad=True gets a .grad holding ∂loss/∂tensor, computed with the chain rule along the computation graph (backpropagation).
*Why it matters:* Without it you would derive and code the gradient of 124M parameters by hand.
*See also:* Computation graph, Training loop

**Autoregressive generation** · `1` · [04_gpt_model §7](../notebooks/04_gpt_model.ipynb)  
Producing text one token at a time, feeding each output back in. Generate a token, append it to the input, run the model again. GPT text generation (chapter 4's generate_text_simple) works exactly like this.
*See also:* Greedy decoding, Next-token prediction

## B

**Base / foundation model** *(also: base model)* · `1` · [01_understanding_llms §4](../notebooks/01_understanding_llms.ipynb)  
A pretrained LLM before any fine-tuning. It continues text rather than following instructions. Fine-tuning adapts it to a task (chapter 6) or to following instructions (chapter 7).
*See also:* Pretraining, Fine-tuning

**Batch norm vs layer norm** · `4` · [04_gpt_model §2](../notebooks/04_gpt_model.ipynb)  
Normalize across the batch vs within each example. Batch norm depends on the other examples in the batch, which breaks down for small or varying batch sizes. Layer norm treats every token on its own, so it behaves the same for any batch size.
*See also:* Layer normalization

**Bigram model (mini project)** · `1` · [01_understanding_llms §5](../notebooks/01_understanding_llms.ipynb)  
The simplest language model: next character from the current one. Count which character follows which, turn counts into probabilities, sample. It shares the GPT's objective (next-token prediction) and loss (cross-entropy) but sees only one token of context.
*Why it matters:* A 20-line baseline that makes perplexity concrete.
*See also:* Perplexity

**Byte pair encoding (BPE)** *(also: byte pair encoding, subword)* · `2` · [02_working_with_text §5](../notebooks/02_working_with_text.ipynb)  
A subword tokenizer built by repeatedly merging the most frequent pair. Start with single bytes (characters). Count adjacent pairs, merge the most frequent into a new token, repeat until the vocabulary is big enough. Frequent words become one token, rare words split into pieces.
*Why it matters:* No word is ever unknown, and the vocabulary stays a fixed size (50,257 for GPT-2).
*See also:* tiktoken, Tokenization

## C

**Causal (masked) attention** *(also: masked attention, causal mask)* · `3` · [03_attention §4](../notebooks/03_attention.ipynb)  
Each token may attend only to itself and earlier tokens. During next-token training the model must not see the answer, so attention to future positions is masked out. The weight matrix becomes lower-triangular.
*Why it matters:* Without it, training is cheating.
*See also:* Masking with −∞, Decoder-only model (GPT)

**Chapter 6 results** · `6` · [06_finetune_classification §8](../notebooks/06_finetune_classification.ipynb)  
97.21% train, 97.32% validation, 95.67% test accuracy after 5 epochs. Before training: about 45–49% (a random head on balanced classes). The book's run took 5.65 minutes. lr 5e-5, weight_decay 0.1, batch size 8.
*See also:* Classification fine-tuning

**Classification accuracy** · `6` · [06_finetune_classification §6](../notebooks/06_finetune_classification.ipynb)  
The fraction of examples whose argmax label is correct. Accuracy is easy to read but cannot be optimized directly (not differentiable), so training minimizes cross-entropy and reports accuracy.
*See also:* Cross-entropy loss

**Classification fine-tuning** · `6` · [06_finetune_classification §1](../notebooks/06_finetune_classification.ipynb)  
Training a pretrained LLM to output one of a fixed set of labels. Here: spam or not spam. Cheaper and more specialized than instruction fine-tuning; the model can only answer with the classes it was trained on.
*See also:* Instruction fine-tuning, Classification head

**Classification head** *(also: out_head)* · `6` · [06_finetune_classification §5](../notebooks/06_finetune_classification.ipynb)  
Replace the 50,257-way output layer with a 2-way one. model.out_head = nn.Linear(768, 2): two logits, 'not spam' (0) and 'spam' (1). It is new and random, so it must be trained.
*See also:* Freezing layers

**classify_review** · `6` · [06_finetune_classification §9](../notebooks/06_finetune_classification.ipynb)  
Inference helper: tokenize, truncate/pad, run the model, argmax. Returns 'spam' or 'not spam' for new text. (The printed book uses pos_emb.weight.shape[1] for the context length; shape[0] is correct.)
*See also:* Padding

**Computation graph** · `A` · [00_pytorch_primer §2](../notebooks/00_pytorch_primer.ipynb)  
The record PyTorch keeps of every operation in a forward pass. Each result remembers how it was computed. That record is what autograd walks backwards to compute gradients. Inside torch.no_grad() no graph is built, which saves memory during evaluation.
*See also:* Autograd, torch.no_grad()

**Context vector** *(also: z)* · `3` · [03_attention §2](../notebooks/03_attention.ipynb)  
The weighted sum of value vectors: a token's attention output. An enriched embedding that mixes in information from the other tokens. For 'journey' in the book's 6-token example (no trainable weights): [0.4419, 0.6515, 0.5683].
*See also:* Self-attention

**Cosine decay** *(also: cosine annealing, schedule)* · `D` · [08_training_loop_extras §2](../notebooks/08_training_loop_extras.ipynb)  
After warmup, lower the learning rate along a half cosine to a minimum. lr = min_lr + (peak − min_lr) · ½ (1 + cos(π · progress)). Slows the steps down as training approaches a minimum.
*See also:* Learning-rate warmup

**Cropping to the context length** *(also: context window)* · `4` · [04_gpt_model §7](../notebooks/04_gpt_model.ipynb)  
Feed the model only the last context_length tokens. The positional embedding table has context_length rows (1024 for GPT-2), so longer inputs cannot be embedded. idx[:, -context_size:] keeps the most recent tokens.
*See also:* Positional embedding

**Cross-entropy loss** *(also: loss, negative log likelihood, NLL)* · `5` · [05_pretraining §2](../notebooks/05_pretraining.ipynb)  
The average negative log probability the model gives to the correct next tokens. Logits → softmax → probability of each target token → log → mean → negate. In PyTorch: cross_entropy(logits.flatten(0, 1), targets.flatten()). Lower is better; 0 means certain and correct.
*See also:* Perplexity, Logits

**Custom collate function** *(also: custom_collate_fn, collate_fn)* · `7` · [07_finetune_instructions §2](../notebooks/07_finetune_instructions.ipynb)  
Builds each batch: pad, shift targets, mask padding, move to device. Pad to the longest sequence in this batch with 50256; targets = inputs shifted by one; replace every padding token in the targets except the first with −100; optionally truncate to allowed_max_length.
*See also:* ignore_index = −100, Padding

## D

**Data type (dtype)** · `A` · [00_pytorch_primer §1](../notebooks/00_pytorch_primer.ipynb)  
The number format of a tensor, such as float32 or int64. Token IDs are int64, weights and activations float32 by default. Lower precision (bfloat16, float16) halves memory and speeds up GPUs. Convert with .to(torch.float32).
*Why it matters:* A float32 parameter takes 4 bytes; that is how the book gets 621.83 MB for 163M parameters.
*See also:* Model memory

**Dataset and DataLoader** *(also: DataLoader)* · `A` · [00_pytorch_primer §4](../notebooks/00_pytorch_primer.ipynb)  
Dataset says what one example is (__getitem__, __len__); DataLoader batches, shuffles and loads them. Options used throughout the book: batch_size, shuffle (training only), drop_last (avoid a tiny last batch) and num_workers (parallel loading processes; 0 is safest in notebooks).
*See also:* Sliding window sampling, Custom collate function

**Decoder-only model (GPT)** *(also: GPT)* · `1` · [01_understanding_llms §2](../notebooks/01_understanding_llms.ipynb)  
A transformer trained to predict the next word. GPT keeps only the decoder half of the original transformer, with causal attention (no peeking at future tokens). Simple, scalable, and good at generating text.
*See also:* Encoder-only model (BERT), Causal (masked) attention

**Device (CPU, CUDA, MPS)** *(also: GPU, cuda, mps)* · `A` · [00_pytorch_primer §7](../notebooks/00_pytorch_primer.ipynb)  
Where tensors live and computations run. Move the model and every batch with .to(device). Tensors on different devices cannot be combined. Apple Silicon uses 'mps'. Multi-GPU training uses DistributedDataParallel (DDP).
*See also:* DistributedDataParallel (DDP)

**DistributedDataParallel (DDP)** · `A` · [00_pytorch_primer §7](../notebooks/00_pytorch_primer.ipynb)  
PyTorch's way to train one model on several GPUs. Each GPU holds a copy of the model and processes a different slice of the data; gradients are averaged across GPUs after each backward pass.
*See also:* Device (CPU, CUDA, MPS)

**Dot product** · `3` · [03_attention §2](../notebooks/03_attention.ipynb)  
Multiply two vectors element by element and add: a similarity score. Large when the vectors point the same way, near zero when unrelated, negative when opposed. Attention scores are dot products between a query and each key.
*See also:* Attention scores

**Dropout** *(also: drop_rate)* · `3` · [03_attention §4](../notebooks/03_attention.ipynb)  
Randomly zeroing a fraction of values during training to reduce overfitting. Kept values are scaled by 1 / (1 − p) so the expected total stays the same. Used on attention weights, embeddings and residual branches (GPT-2: p = 0.1). Disabled by model.eval().
*See also:* model.train() and model.eval()

## E

**Embedding** *(also: vector)* · `2` · [02_working_with_text §1](../notebooks/02_working_with_text.ipynb)  
A vector of numbers that represents a discrete item such as a token. Neural networks compute with continuous numbers, so each token ID is mapped to a trainable vector (768 numbers in GPT-2 small, 12,288 in GPT-3). Similar tokens end up with similar vectors.
*See also:* Token embedding layer, Word2Vec

**Emergent behavior** · `1` · [01_understanding_llms §2](../notebooks/01_understanding_llms.ipynb)  
Abilities a model shows without being trained for them explicitly. GPT models trained only on next-word prediction can translate, summarize or answer questions, because such patterns appear in their training text.
*See also:* Next-token prediction

**Encoder-only model (BERT)** *(also: BERT)* · `1` · [01_understanding_llms §2](../notebooks/01_understanding_llms.ipynb)  
A transformer trained to fill in masked words. BERT reads the whole sentence in both directions and predicts hidden words. It is strong at understanding tasks such as classification, not at generating text.
*See also:* Decoder-only model (GPT)

## F

**Feed-forward network** *(also: FFN, MLP, ff)* · `4` · [04_gpt_model §3](../notebooks/04_gpt_model.ipynb)  
Linear(768 → 3072) → GELU → Linear(3072 → 768), applied to each token. Expands to 4× the embedding size, applies the nonlinearity, projects back. 4,722,432 parameters per block in GPT-2 small: about two thirds of each block.
*See also:* GELU, Transformer block

**Fine-tuning** · `1` · [01_understanding_llms §4](../notebooks/01_understanding_llms.ipynb)  
Further training of a pretrained model on a smaller, labeled dataset. Two flavours in the book: classification fine-tuning (output a class label, chapter 6) and instruction fine-tuning (follow instructions, chapter 7).
*See also:* Classification fine-tuning, Instruction fine-tuning

**FlashAttention** · `X` · [03_attention §5](../notebooks/03_attention.ipynb)  
Exact attention computed in tiles so the n × n matrix never sits in slow GPU memory. Same result as the book's MultiHeadAttention, much faster for long sequences. PyTorch's scaled_dot_product_attention can use it.
*See also:* Scaled dot-product attention

**Freezing layers** *(also: requires_grad)* · `6` · [06_finetune_classification §5](../notebooks/06_finetune_classification.ipynb)  
Setting requires_grad = False so the optimizer leaves those weights alone. Chapter 6 freezes everything, then unfreezes the last transformer block, the final norm and the new head. Fewer trainable weights: faster training and less forgetting.
*See also:* Classification head, LoRA (low-rank adaptation)

## G

**GELU** *(also: activation)* · `4` · [04_gpt_model §3](../notebooks/04_gpt_model.ipynb)  
A smooth activation function: x · Φ(x), usually computed with a tanh approximation. Like ReLU for large positive or negative inputs, but smooth around zero and slightly negative for small negative inputs, so those neurons still receive gradients.
*See also:* Feed-forward network, SwiGLU

**generate()** · `5` · [05_pretraining §5](../notebooks/05_pretraining.ipynb)  
Chapter 5's generation loop with temperature, top-k and an end token. Crop the context → logits of the last position → top-k filter → divide by temperature → softmax → sample (or argmax when temperature is 0) → append; stop early at eos_id.
*See also:* Temperature, Top-k sampling

**GPT-2 sizes** · `4` · [04_gpt_model §6](../notebooks/04_gpt_model.ipynb)  
small 124M, medium 355M, large 774M, XL 1558M. emb_dim / layers / heads: small 768/12/12, medium 1024/24/16, large 1280/36/20, XL 1600/48/25. All share the vocabulary (50,257) and context length (1,024).
*See also:* GPT_CONFIG_124M

**GPT-3's training data** · `1` · [01_understanding_llms §3](../notebooks/01_understanding_llms.ipynb)  
300 billion tokens sampled from a 499-billion-token mix. CommonCrawl (filtered) 410B tokens, WebText2 19B, Books1 12B, Books2 55B, Wikipedia 3B. GPT-3 has 175B parameters and 96 transformer layers.
*See also:* Pretraining

**GPT_CONFIG_124M** *(also: config, hyperparameters)* · `4` · [04_gpt_model §1](../notebooks/04_gpt_model.ipynb)  
The settings of GPT-2 small. vocab_size 50257, context_length 1024, emb_dim 768, n_heads 12, n_layers 12, drop_rate 0.1, qkv_bias False (True when loading OpenAI's weights). Chapter 5 trains with context_length 256.
*See also:* GPT-2 sizes

**GPTModel** *(also: GPT, architecture)* · `4` · [04_gpt_model §6](../notebooks/04_gpt_model.ipynb)  
The full model: embeddings → 12 blocks → final norm → output head. tok_emb(ids) + pos_emb(positions) → drop_emb → trf_blocks → final_norm → out_head. The output is (batch, tokens, 50257) logits: a score for every possible next token at every position.
*See also:* Transformer block, Logits, Parameter count

**Gradient clipping** *(also: clip_grad_norm_, max_norm)* · `D` · [08_training_loop_extras §3](../notebooks/08_training_loop_extras.ipynb)  
If the total gradient norm exceeds max_norm, scale all gradients down to max_norm. torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) after backward() and before step(). The direction is kept; only the length shrinks.
*See also:* L2 norm

**Greedy decoding** *(also: argmax, generate_text_simple)* · `4` · [04_gpt_model §7](../notebooks/04_gpt_model.ipynb)  
Always pick the most likely next token (argmax). Deterministic and often repetitive. No softmax needed: the largest logit is also the largest probability.
*See also:* Temperature, Top-k sampling

**Grouped-query attention (GQA)** · `X` · [PAPER §8](../docs/PAPER.md#8-what-changed-after-gpt-2)  
Several query heads share one key/value head. Cuts the size of the KV cache (and memory traffic) with little loss in quality. Used in Llama 2 70B, Llama 3 and many others.
*See also:* Multi-head attention, KV cache

## H

**Head dimension** · `3` · [03_attention §5](../notebooks/03_attention.ipynb)  
d_out / num_heads: the size of each head's queries, keys and values. 768 / 12 = 64 in GPT-2 small. The heads together still produce 768 features.
*See also:* Multi-head attention

## I

**ignore_index = −100** · `7` · [07_finetune_instructions §2](../notebooks/07_finetune_instructions.ipynb)  
Targets equal to −100 are skipped by PyTorch's cross_entropy. Used to keep padding out of the loss. The first <|endoftext|> stays a real target so the model learns when to stop.
*See also:* Custom collate function, Masking the instruction

**Input embeddings** · `2` · [02_working_with_text §8](../notebooks/02_working_with_text.ipynb)  
Token embeddings + positional embeddings: the model's real input. Shape (batch, tokens, emb_dim), e.g. (8, 4, 256) in the chapter 2 example. The (tokens, emb_dim) positional part broadcasts over the batch.
*See also:* Token embedding layer, Positional embedding

**Instruction fine-tuning** *(also: SFT, supervised fine-tuning)* · `7` · [07_finetune_instructions §1](../notebooks/07_finetune_instructions.ipynb)  
Supervised training on instruction–response pairs so the model follows instructions. Turns a text-completing base model into an assistant. Also called supervised fine-tuning (SFT).
*See also:* Prompt formats (Alpaca, Phi-3), Classification fine-tuning

## K

**KV cache** · `X` · [PAPER §8](../docs/PAPER.md#8-what-changed-after-gpt-2)  
Store the keys and values of earlier tokens during generation instead of recomputing them. Each new token then needs attention only for itself against the cached keys and values. Big speed-up for long generations, at the cost of memory that grows with the sequence length.
*See also:* Grouped-query attention (GQA), Autoregressive generation

## L

**L2 norm** *(also: Euclidean norm)* · `D` · [08_training_loop_extras §3](../notebooks/08_training_loop_extras.ipynb)  
The length of a vector: square root of the sum of squares. For gradient clipping, all gradients of all parameters count as one long vector. The book's example [[1, 2], [2, 4]] has norm 5; clipping to 1 multiplies it by 1/5.
*See also:* Gradient clipping

**Large language model (LLM)** *(also: language model)* · `1` · [01_understanding_llms §1](../notebooks/01_understanding_llms.ipynb)  
A deep neural network trained on huge amounts of text to predict the next token. 'Large' means many parameters (GPT-3: 175 billion) and much data (hundreds of billions of tokens). Answering, translating and summarizing all come out of repeatedly predicting the next token.
*Why it matters:* It is the object the whole book builds, piece by piece.
*See also:* Next-token prediction, Transformer, Pretraining

**Layer normalization** *(also: LayerNorm, norm1, norm2, final_norm)* · `4` · [04_gpt_model §2](../notebooks/04_gpt_model.ipynb)  
Rescales each token's vector to mean 0 and variance 1, then applies a learned scale and shift. Computed across the 768 features of each token separately: (x − mean) / sqrt(var + eps) · scale + shift. Keeps activations in a stable range so deep networks train reliably.
*See also:* Batch norm vs layer norm, RMSNorm, Pre-LayerNorm

**Learning-rate warmup** *(also: warm-up)* · `D` · [08_training_loop_extras §1](../notebooks/08_training_loop_extras.ipynb)  
Increase the learning rate linearly from a small value to its peak over the first steps. Early gradients from random weights are large and noisy; small early steps avoid destabilizing updates. Typical warmup: 0.1–20% of all steps (appendix D: 20%, 27 steps).
*See also:* Cosine decay

**LLM-as-a-judge** *(also: judge, evaluation, Llama 3)* · `7` · [07_finetune_instructions §7](../notebooks/07_finetune_instructions.ipynb)  
Using a stronger LLM to score the fine-tuned model's answers. The book asks Llama 3 8B (run locally with Ollama) to score each of the 110 test answers from 0 to 100; the average is 50.32. Cheap and automatic, but the judge has its own biases.
*See also:* Ollama

**Loading OpenAI's GPT-2 weights** *(also: pretrained weights, safetensors)* · `5` · [05_pretraining §7](../notebooks/05_pretraining.ipynb)  
Copy the published weights into our GPTModel. Requires context_length 1024 and qkv_bias True. The repo downloads them as one safetensors file (548 MB for 124M) instead of the book's TensorFlow checkpoint.
*See also:* Weight mapping

**Logits** · `A` · [00_pytorch_primer §3](../notebooks/00_pytorch_primer.ipynb)  
The raw, unnormalized outputs of the last layer. Softmax turns logits into probabilities. PyTorch's cross_entropy expects logits (it applies log-softmax itself, which is numerically safer). A GPT outputs 50,257 logits per position, one per vocabulary token.
*See also:* Softmax, Cross-entropy loss

**LoRA (low-rank adaptation)** *(also: low-rank adaptation, PEFT, adapter)* · `E` · [09_lora §3](../notebooks/09_lora.ipynb)  
Fine-tune by learning a small low-rank update A·B while the original weights stay frozen. For a 768 × 768 weight, r = 16 means A (768 × 16) and B (16 × 768): 24,576 trainable numbers instead of 589,824. Output = x W + α · x A B.
*Why it matters:* The most widely used parameter-efficient fine-tuning method.
*See also:* LoRA rank r, LoRA initialization, Merging LoRA weights

**LoRA alpha** · `E` · [09_lora §5](../notebooks/09_lora.ipynb)  
A scaling factor for the LoRA update. The book multiplies the update by α. The LoRA paper and Hugging Face PEFT multiply by α / r, so the same numbers mean different update sizes in the two conventions.
*See also:* LoRA rank r

**LoRA initialization** · `E` · [09_lora §3](../notebooks/09_lora.ipynb)  
A random (Kaiming), B zeros: the update A·B starts at exactly zero. So the wrapped model starts identical to the pretrained one: same accuracy before training (46.25% / 45.00% / 48.75% on the spam task).
*See also:* LoRA (low-rank adaptation)

**LoRA parameter counts (spam task)** · `E` · [09_lora §3](../notebooks/09_lora.ipynb)  
124,441,346 before; 0 after freezing; 2,666,528 with LoRA. Per block: 4 attention matrices × 24,576 + 2 feed-forward matrices × 61,440 = 221,184; × 12 = 2,654,208; plus 12,320 for the head's LoRA path.
*See also:* LoRA (low-rank adaptation)

**LoRA rank r** · `E` · [09_lora §3](../notebooks/09_lora.ipynb)  
The inner dimension of A and B; it caps the rank of the update. Small r = fewer parameters but less expressive updates. The book uses r = 16 and α = 16. Trainable parameters grow linearly with r.
*See also:* LoRA (low-rank adaptation), LoRA alpha

## M

**Masking the instruction** · `7` · [07_finetune_instructions §2](../notebooks/07_finetune_instructions.ipynb)  
Also replacing the prompt's target tokens with −100. Then the loss covers only the response. The book's exercise 7.2 finds it performs slightly worse here (about 4 points); results vary by dataset.
*See also:* ignore_index = −100

**Masking with −∞** *(also: masked_fill, -inf, triu)* · `3` · [03_attention §4](../notebooks/03_attention.ipynb)  
Set future scores to −∞ before softmax so their weights become exactly 0. e^(−∞) = 0, and the remaining weights still sum to 1. The alternative (zero the upper triangle after softmax, then renormalize each row) gives the same result with more work.
*See also:* Causal (masked) attention

**Matrix multiplication (@)** *(also: dot product, @)* · `A` · [00_pytorch_primer §1](../notebooks/00_pytorch_primer.ipynb)  
The core operation of neural networks: rows times columns. A @ B needs A's last dimension to equal B's second-to-last. With batches, PyTorch multiplies the last two dimensions and broadcasts the rest. Attention scores are queries @ keys.transpose(...).
*See also:* Dot product

**max_length and stride** · `2` · [02_working_with_text §6](../notebooks/02_working_with_text.ipynb)  
Window size and step size of the sliding window. max_length = tokens per input (256 in chapter 5). stride = how far the window moves. stride = max_length means no overlap (each token used once); a smaller stride creates overlapping, more correlated examples.
*See also:* Sliding window sampling

**Merging LoRA weights** · `E` · [09_lora §5](../notebooks/09_lora.ipynb)  
After training, fold the update into the weight: W' = W + α (A B)ᵀ. The merged layer is an ordinary Linear layer, so inference costs nothing extra. Keep A and B separate instead to swap task adapters on one base model.
*See also:* LoRA (low-rank adaptation)

**Mixture of experts (MoE)** · `X` · [PAPER §8](../docs/PAPER.md#8-what-changed-after-gpt-2)  
Many feed-forward 'experts' per block; a router sends each token to a few. Total parameters grow a lot while compute per token stays modest (only the chosen experts run). Used in DeepSeek V3, Qwen3 MoE and Llama 4.
*See also:* Feed-forward network

**Model choice in chapter 7** · `7` · [07_finetune_instructions §4](../notebooks/07_finetune_instructions.ipynb)  
The book fine-tunes GPT-2 medium (355M); 124M is too weak to follow instructions well. Training: 2 epochs, AdamW lr 5e-5, weight_decay 0.1, batch size 8. This repo defaults to 124M (LLMFS_CH7_MODEL selects medium).
*See also:* GPT-2 sizes

**Model memory** · `4` · [04_gpt_model §6](../notebooks/04_gpt_model.ipynb)  
Parameters × bytes per parameter: 163M × 4 bytes ≈ 621.83 MB in float32. Training needs several times more (gradients, optimizer state, activations). bfloat16 halves the weights' memory.
*See also:* Data type (dtype), Parameter count

**model.train() and model.eval()** · `A` · [00_pytorch_primer §5](../notebooks/00_pytorch_primer.ipynb)  
Switch layers that behave differently in training, mainly dropout. train() turns dropout on; eval() turns it off for deterministic evaluation and generation. This is separate from torch.no_grad(), which stops gradient tracking.
*See also:* Dropout, torch.no_grad()

**Multi-head attention** *(also: MHA, heads)* · `3` · [03_attention §5](../notebooks/03_attention.ipynb)  
Several attention mechanisms run in parallel, then combined. Each head has its own Q, K, V projections and can focus on a different kind of relationship. Head outputs are concatenated and passed through out_proj. GPT-2 small: 12 heads of 64 dimensions.
*See also:* Head dimension, Splitting heads with view + transpose, Output projection (out_proj)

**Multinomial sampling** · `5` · [05_pretraining §5](../notebooks/05_pretraining.ipynb)  
Draw the next token at random according to its probability. torch.multinomial(probs, num_samples=1). In the book's 1,000-draw experiment 'forward' comes up 582 times, 'toward' 343, 'closer' 73 and 'pizza' never.
*See also:* Temperature

## N

**Next-token prediction** *(also: next-word prediction, language modeling)* · `1` · [01_understanding_llms §5](../notebooks/01_understanding_llms.ipynb)  
The single training task of a GPT: guess the next token. Given 'Every effort moves you', predict 'forward'. Repeating this over billions of sentences forces the model to learn grammar, facts and patterns of reasoning present in the text.
*Why it matters:* It needs no human labels, which is why LLMs can learn from the whole internet.
*See also:* Self-supervised learning, Autoregressive generation

**nn.Module** · `A` · [00_pytorch_primer §3](../notebooks/00_pytorch_primer.ipynb)  
The base class for every model and layer in PyTorch. Define layers in __init__ and the computation in forward. Modules nest (a GPTModel contains TransformerBlocks, which contain MultiHeadAttention…), and .parameters() finds all trainable weights.
*See also:* Parameters (weights)

## O

**Ollama** · `7` · [07_finetune_instructions §7](../notebooks/07_finetune_instructions.ipynb)  
A program that runs open-weight LLMs on your own computer behind a local HTTP API. The book queries http://localhost:11434/api/chat with model 'llama3'. Needed only for chapter 7's scoring step.
*See also:* LLM-as-a-judge

**Output projection (out_proj)** · `3` · [03_attention §5](../notebooks/03_attention.ipynb)  
A Linear layer applied after concatenating the heads. Mixes the heads' outputs together. Not strictly required, but used in GPT-2 and most LLMs.
*See also:* Multi-head attention

**Overfitting** *(also: memorization)* · `5` · [05_pretraining §4](../notebooks/05_pretraining.ipynb)  
Doing well on training data but not on new data. In chapter 5, training loss falls below 1 while validation loss stays near 6.5, and the model recites passages of the story. Expected with 5,145 tokens and 10 epochs.
*See also:* Training and validation split

## P

**Padding** *(also: pad token)* · `6` · [06_finetune_classification §3](../notebooks/06_finetune_classification.ipynb)  
Making sequences the same length by appending a pad token. Chapter 6 pads every message to the longest training message (120 tokens) with <|endoftext|> (50256). Chapter 7 pads each batch only to its own longest sequence.
*See also:* Special tokens, Custom collate function

**Parameter count** *(also: 124M, 163M)* · `4` · [04_gpt_model §6](../notebooks/04_gpt_model.ipynb)  
163,009,536 for the book's GPTModel; 124,412,160 with weight tying. Token embeddings 38.6M, positional 0.8M, 12 blocks × 7.09M (attention 2,360,064 + feed-forward 4,722,432 + norms 3,072) = 85.0M, final norm 1,536, output head 38.6M.
*See also:* Weight tying, Model memory

**Parameters (weights)** *(also: weights)* · `A` · [00_pytorch_primer §3](../notebooks/00_pytorch_primer.ipynb)  
The trainable numbers of a model. Count them with sum(p.numel() for p in model.parameters() if p.requires_grad). The appendix A example network (50 → 30 → 20 → 3) has 2,213. GPT-2 small has 124 million.
*See also:* Parameter count

**Perplexity** · `5` · [05_pretraining §2](../notebooks/05_pretraining.ipynb)  
exp(cross-entropy): roughly how many tokens the model is choosing between. An untrained GPT has perplexity about the vocabulary size (the book's example: 48,725.8, i.e. exp(10.794)). Perplexity 1 would mean perfect certainty.
*See also:* Cross-entropy loss

**Positional embedding** *(also: pos_emb, wpe, position)* · `2` · [02_working_with_text §8](../notebooks/02_working_with_text.ipynb)  
A vector added to each token embedding to encode its position. Self-attention has no built-in notion of order, so position must be added. GPT uses learned absolute positional embeddings: nn.Embedding(context_length, emb_dim), one row per position.
*See also:* Absolute vs relative positions, RoPE (rotary positional embeddings)

**Pre-LayerNorm** · `4` · [04_gpt_model §5](../notebooks/04_gpt_model.ipynb)  
Normalizing before attention and feed-forward, inside the residual branch. GPT-2 does this; the original 2017 transformer normalized after the addition (post-LN). Pre-LN trains more stably, especially in deep models.
*See also:* Transformer block, Layer normalization

**Preference fine-tuning** *(also: RLHF, DPO)* · `7` · [07_finetune_instructions §8](../notebooks/07_finetune_instructions.ipynb)  
A further stage that trains on which of two answers humans prefer. RLHF (InstructGPT) or DPO. Makes answers more helpful and better aligned. Not covered in the book's code; the natural next step.
*See also:* Instruction fine-tuning

**Pretraining** · `1` · [01_understanding_llms §4](../notebooks/01_understanding_llms.ipynb)  
The first, expensive training stage on large unlabeled text. Produces a base (foundation) model that can complete text. GPT-3's pretraining was estimated at $4.6 million of compute; chapter 5 does a tiny version on one short story.
*See also:* Fine-tuning, Base / foundation model

**Prompt formats (Alpaca, Phi-3)** *(also: Alpaca, Phi-3, template)* · `7` · [07_finetune_instructions §1](../notebooks/07_finetune_instructions.ipynb)  
A fixed template that frames each example. Alpaca: 'Below is an instruction that describes a task…' then '### Instruction:', optional '### Input:', '### Response:'. Phi-3: '<|user|>' … '<|assistant|>'. The book uses Alpaca; Phi-3 is shorter.
*See also:* Instruction fine-tuning

**PyTorch** · `A` · [00_pytorch_primer §1](../notebooks/00_pytorch_primer.ipynb)  
A Python library for tensors, automatic differentiation and neural networks. Three parts matter for this book: a tensor library (like NumPy, but it can run on GPUs), autograd (computes gradients automatically) and torch.nn (building blocks for models, losses and optimizers).
*Why it matters:* Every line of the book's code is PyTorch.
*See also:* Tensor, Autograd, nn.Module

## Q

**Query, key, value** *(also: Q K V, W_query, W_key, W_value)* · `3` · [03_attention §3](../notebooks/03_attention.ipynb)  
Three learned projections of every token. Query: what this token is looking for. Key: what each token offers for matching. Value: the content that actually gets mixed. Computed as x @ W_query, x @ W_key, x @ W_value.
*Why it matters:* Separate roles let a token match on one aspect but pass along another.
*See also:* Scaled dot-product attention

## R

**Reasoning models** · `X` · [PAPER §8](../docs/PAPER.md#8-what-changed-after-gpt-2)  
LLMs trained to write out intermediate reasoning before the final answer. Often trained with reinforcement learning on verifiable rewards (math, code). The subject of Raschka's follow-up book, Build a Reasoning Model (From Scratch).
*See also:* Preference fine-tuning

**register_buffer** · `3` · [03_attention §4](../notebooks/03_attention.ipynb)  
Stores a non-trainable tensor (the causal mask) inside a module. Buffers move with model.to(device) and are saved in the state_dict, but the optimizer ignores them.
*See also:* Causal (masked) attention, Device (CPU, CUDA, MPS)

**RMSNorm** · `X` · [PAPER §8](../docs/PAPER.md#8-what-changed-after-gpt-2)  
Layer norm without mean subtraction or shift: divide by the root mean square, then scale. Slightly cheaper, works as well in practice; the default in Llama-style models.
*See also:* Layer normalization

**RoPE (rotary positional embeddings)** *(also: rotary)* · `X` · [PAPER §8](../docs/PAPER.md#8-what-changed-after-gpt-2)  
Encode positions by rotating query and key vectors by position-dependent angles. Attention scores then depend on the relative distance between tokens. Used by Llama, Qwen, Gemma and most current open models instead of GPT-2's learned absolute embeddings.
*See also:* Positional embedding

## S

**Saving the optimizer state** · `5` · [05_pretraining §6](../notebooks/05_pretraining.ipynb)  
Store the optimizer's state_dict along with the model's. AdamW keeps two running averages per parameter. Resuming without them restarts its adaptive step sizes and changes how training continues.
*See also:* state_dict, AdamW

**Scaled dot-product attention** *(also: sqrt d_k, √d_k, scaling)* · `3` · [03_attention §3](../notebooks/03_attention.ipynb)  
softmax(Q Kᵀ / √d_k) V. Dividing by the square root of the key dimension keeps the scores' spread near 1. Without it, scores grow with dimension, softmax becomes nearly one-hot and gradients vanish.
*See also:* Query, key, value, Softmax

**Self-attention** *(also: attention)* · `3` · [03_attention §2](../notebooks/03_attention.ipynb)  
Every token builds its new representation from a weighted mix of all tokens in the same sequence. For each token: score how relevant every token is, turn the scores into weights with softmax, and take the weighted sum. 'Self' means queries, keys and values all come from the same sequence.
*Why it matters:* It is the engine of the transformer.
*See also:* Attention scores, Attention weights, Context vector, Query, key, value

**Self-supervised learning** · `1` · [01_understanding_llms §4](../notebooks/01_understanding_llms.ipynb)  
Learning where the labels come from the data itself. In next-token prediction, each token's label is simply the token that follows it in the text. No one has to annotate anything.
*See also:* Next-token prediction

**SelfAttention_v1 vs v2** · `3` · [03_attention §3](../notebooks/03_attention.ipynb)  
Same math; v2 uses nn.Linear instead of raw nn.Parameter. nn.Linear brings a better default weight initialization and optional bias (qkv_bias). Copying v2's weights into v1 (transposed) gives identical outputs.
*See also:* Query, key, value

**Shortcut (residual) connection** *(also: residual, skip connection)* · `4` · [04_gpt_model §4](../notebooks/04_gpt_model.ipynb)  
Add a layer's input to its output: x + f(x). Gives gradients a direct path back through the network. In the book's 5-layer demo the first layer's mean gradient is 0.2217 with shortcuts and 0.0002 without.
*Why it matters:* Deep stacks (12 to 100+ blocks) would barely train without it.
*See also:* Vanishing gradients

**Sliding window sampling** *(also: input-target pairs)* · `2` · [02_working_with_text §6](../notebooks/02_working_with_text.ipynb)  
Cutting a long token sequence into overlapping input–target pairs. Take max_length tokens as input; the target is the same window shifted one token to the right, so every position has its own 'next token' to predict. Move the window by stride tokens.
*Why it matters:* This is how one story becomes thousands of training examples.
*See also:* max_length and stride, Next-token prediction

**SMS Spam Collection** *(also: spam)* · `6` · [06_finetune_classification §2](../notebooks/06_finetune_classification.ipynb)  
The chapter 6 dataset: 4,825 'ham' and 747 'spam' text messages. Balanced by keeping 747 random ham messages (undersampling): 1,494 total, split 70/10/20 into 1,045 / 149 / 300.
*See also:* Undersampling

**Softmax** · `3` · [03_attention §2](../notebooks/03_attention.ipynb)  
Turns numbers into positive weights that sum to 1: exp(x) / Σ exp(x). Better than dividing by the sum: it handles negative and extreme values and gives well-behaved gradients. Applied row by row (dim=-1) to attention scores, and to logits to get next-token probabilities.
*See also:* Attention weights, Temperature

**Special tokens** *(also: <|endoftext|>, <|unk|>, endoftext)* · `2` · [02_working_with_text §4](../notebooks/02_working_with_text.ipynb)  
Tokens with a reserved meaning, such as <|endoftext|> and <|unk|>. <|unk|> replaces unknown words (chapter 2's V2 tokenizer); <|endoftext|> separates documents. Other models use [BOS], [EOS], [PAD]. GPT-2 uses only <|endoftext|> (ID 50256), also as padding.
*See also:* Padding

**Splitting heads with view + transpose** · `3` · [03_attention §5](../notebooks/03_attention.ipynb)  
Reshape (b, n, d_out) into (b, heads, n, head_dim). One big projection computes all heads at once; .view splits the last dimension and .transpose(1, 2) moves heads before tokens so each head does its own attention in one batched matmul.
*Why it matters:* One matrix multiply instead of a Python loop over heads: that is the efficiency win over the wrapper.
*See also:* Multi-head attention, view vs reshape

**state_dict** · `A` · [00_pytorch_primer §6](../notebooks/00_pytorch_primer.ipynb)  
A dictionary of a model's (or optimizer's) tensors, used to save and load. torch.save(model.state_dict(), path), then model.load_state_dict(torch.load(path)). Saving the optimizer's state_dict too lets you resume training exactly.
*See also:* Saving the optimizer state

**SwiGLU** *(also: SiLU, gated)* · `X` · [PAPER §8](../docs/PAPER.md#8-what-changed-after-gpt-2)  
A gated feed-forward network: (SiLU(x W₁) ⊙ x W₃) W₂. Replaces GELU's single path with a gated one; most modern LLMs use it.
*See also:* Feed-forward network, GELU

## T

**Temperature** · `5` · [05_pretraining §5](../notebooks/05_pretraining.ipynb)  
Divide the logits by T before softmax to control randomness. T < 1 sharpens the distribution (safer, more repetitive); T > 1 flattens it (more diverse, more nonsense). T → 0 approaches greedy decoding.
*See also:* Top-k sampling, Multinomial sampling

**Tensor** *(also: array)* · `A` · [00_pytorch_primer §1](../notebooks/00_pytorch_primer.ipynb)  
An n-dimensional array of numbers with a shape and a data type. Rank 0 is a scalar, rank 1 a vector, rank 2 a matrix, rank 3+ a higher-order tensor. In an LLM almost everything is a tensor of shape (batch, tokens, features). Integers default to int64 and floats to float32.
*Why it matters:* Reading shapes is the single most useful debugging skill in this book.
*See also:* Data type (dtype), view vs reshape

**The book's three stages** · `1` · [01_understanding_llms §4](../notebooks/01_understanding_llms.ipynb)  
Build the LLM, pretrain it, fine-tune it. Stage 1: data preparation and sampling, attention, architecture (chapters 2–4). Stage 2: training loop, evaluation, loading pretrained weights (chapter 5). Stage 3: fine-tuning into a classifier and an assistant (chapters 6–7).
*Why it matters:* It is the map the whole repo follows.
*See also:* Pretraining, Fine-tuning

**The cost of real pretraining** · `5` · [05_pretraining §3](../notebooks/05_pretraining.ipynb)  
Llama 2 7B: 184,320 A100 GPU hours, 2 trillion tokens, about $690,000. Which is why the book pretrains on one short story and then loads OpenAI's weights.
*See also:* Pretraining

**The instruction dataset** · `7` · [07_finetune_instructions §1](../notebooks/07_finetune_instructions.ipynb)  
1,100 entries with 'instruction', 'input' (may be empty) and 'output'. Split 85/10/5 into 935 training, 55 validation and 110 test examples.
*See also:* Prompt formats (Alpaca, Phi-3)

**The problem with long sequences** · `3` · [03_attention §1](../notebooks/03_attention.ipynb)  
Older encoder–decoder RNNs squeezed a whole sentence into one hidden state. The decoder only saw that single compressed state, so information from early words faded in long inputs. Bahdanau attention (2014) let the decoder look back at every input position.
*See also:* Self-attention

**The random-guess loss** · `5` · [05_pretraining §2](../notebooks/05_pretraining.ipynb)  
ln(50,257) ≈ 10.82: the loss of a model that spreads probability evenly. An untrained GPT starts near it (10.99 on The Verdict). Anything much below shows the model has learned something.
*See also:* Cross-entropy loss

**The Verdict** · `2` · [02_working_with_text §2](../notebooks/02_working_with_text.ipynb)  
Edith Wharton's 1908 short story, the book's tiny training text. 20,479 characters; 5,145 tokens with GPT-2's tokenizer (4,690 with chapter 2's simple tokenizer). It is in the public domain.
*See also:* Training and validation split

**tiktoken** · `2` · [02_working_with_text §5](../notebooks/02_working_with_text.ipynb)  
OpenAI's fast BPE tokenizer library. tiktoken.get_encoding('gpt2') gives GPT-2's tokenizer. encode(text, allowed_special={'<|endoftext|>'}) returns IDs; decode(ids) returns text.
*See also:* Byte pair encoding (BPE)

**Token embedding layer** *(also: nn.Embedding, tok_emb, wte)* · `2` · [02_working_with_text §7](../notebooks/02_working_with_text.ipynb)  
nn.Embedding(vocab_size, emb_dim): a trainable lookup table. Row i is the vector of token i. A lookup gives the same result as multiplying a one-hot vector by the weight matrix, only much faster.
*See also:* Embedding, Positional embedding, Weight tying

**Token ID** · `2` · [02_working_with_text §3](../notebooks/02_working_with_text.ipynb)  
The integer that stands for a token. encode() turns text into IDs; decode() turns IDs back into text. IDs are indexes into the embedding table.
*See also:* Vocabulary, Token embedding layer

**Tokenization** · `2` · [02_working_with_text §2](../notebooks/02_working_with_text.ipynb)  
Splitting text into tokens: words, subwords or punctuation. Chapter 2's first tokenizer splits on whitespace and punctuation with a regular expression. GPT-2 uses byte pair encoding instead.
*See also:* Byte pair encoding (BPE), Vocabulary

**Top-k sampling** · `5` · [05_pretraining §5](../notebooks/05_pretraining.ipynb)  
Keep only the k most likely tokens; set the rest to −∞ before sampling. Removes the long tail of unlikely tokens while keeping variety among plausible ones. k = 1 equals greedy decoding.
*See also:* Temperature

**torch.no_grad()** · `A` · [00_pytorch_primer §5](../notebooks/00_pytorch_primer.ipynb)  
A context in which PyTorch does not build a computation graph. Use it for evaluation and generation: less memory, faster. It does not switch off dropout; that is model.eval().
*See also:* model.train() and model.eval()

**train_model (appendix D)** · `D` · [08_training_loop_extras §4](../notebooks/08_training_loop_extras.ipynb)  
train_model_simple plus warmup, cosine decay and gradient clipping. Sets the learning rate in optimizer.param_groups at every step. The peak is read from the optimizer's lr (the book's unused peak_lr = 5e-4 means AdamW's default 0.001 is the real peak).
*See also:* Learning-rate warmup, Cosine decay, Gradient clipping

**Training and validation split** · `5` · [05_pretraining §3](../notebooks/05_pretraining.ipynb)  
90% of the text to train, 10% held out to check generalization. With 256-token windows and batch size 2, The Verdict gives 9 training batches and 1 validation batch. Validation loss tells you whether the model learns patterns or memorizes.
*See also:* Overfitting, The Verdict

**Training loop** · `A` · [00_pytorch_primer §5](../notebooks/00_pytorch_primer.ipynb)  
Repeat: zero the gradients, compute the loss, backpropagate, update the weights. optimizer.zero_grad() → loss = ... → loss.backward() → optimizer.step(). Every training function in the book (chapters 5, 6, 7, appendix D) is this loop plus bookkeeping.
*Why it matters:* Same four lines from a toy network to GPT-2.
*See also:* Autograd, AdamW

**Transformer** *(also: Attention Is All You Need)* · `1` · [01_understanding_llms §2](../notebooks/01_understanding_llms.ipynb)  
The architecture behind modern LLMs (Vaswani et al., 2017). Built for machine translation, it had an encoder (reads the input) and a decoder (writes the output). Its key ingredient is self-attention, which lets every token look at every other token.
*Why it matters:* GPT, BERT, Llama, Qwen: all transformers.
*See also:* Encoder-only model (BERT), Decoder-only model (GPT), Self-attention

**Transformer block** *(also: TransformerBlock, trf_blocks)* · `4` · [04_gpt_model §5](../notebooks/04_gpt_model.ipynb)  
Attention and feed-forward, each wrapped in layer norm, dropout and a shortcut. x = x + drop(att(norm1(x))); x = x + drop(ff(norm2(x))). Input and output shapes are identical, (batch, tokens, 768), which is why 12 blocks can be stacked.
*See also:* Pre-LayerNorm, Multi-head attention, Feed-forward network

## U

**Undersampling** · `6` · [06_finetune_classification §2](../notebooks/06_finetune_classification.ipynb)  
Balancing classes by dropping examples of the majority class. Simple and fast, at the cost of discarding data. The alternative is oversampling or class weights.
*See also:* SMS Spam Collection

**Using the last token's output** · `6` · [06_finetune_classification §5](../notebooks/06_finetune_classification.ipynb)  
Classify from the last position, the only one that has seen every token. With causal attention, position i only sees tokens up to i. So the last position's vector summarizes the whole message: logits = model(x)[:, -1, :].
*Why it matters:* Using the first token instead drops test accuracy to 75% (exercise 6.3).
*See also:* Causal (masked) attention

## V

**Vanishing gradients** · `4` · [04_gpt_model §4](../notebooks/04_gpt_model.ipynb)  
Gradients shrinking toward zero as they flow back through many layers. Then the early layers barely learn. Shortcut connections and normalization are the standard cures.
*See also:* Shortcut (residual) connection

**view vs reshape** · `A` · [00_pytorch_primer §1](../notebooks/00_pytorch_primer.ipynb)  
Two ways to change a tensor's shape without changing its data. .view needs the data to be contiguous in memory; .reshape works always (copying if needed). Multi-head attention uses .view to split 768 features into 12 heads of 64.
*See also:* Splitting heads with view + transpose

**Vocabulary** *(also: vocab)* · `2` · [02_working_with_text §3](../notebooks/02_working_with_text.ipynb)  
A mapping from every known token to an integer ID. Built by sorting the unique tokens of a text. The Verdict gives 1,130 tokens; adding <|endoftext|> (1130) and <|unk|> (1131) makes 1,132. GPT-2's BPE vocabulary has 50,257 entries.
*See also:* Token ID, Special tokens

## W

**Weight decay** · `5` · [05_pretraining §4](../notebooks/05_pretraining.ipynb)  
Shrinking weights slightly at every step to discourage large values. A regularizer. AdamW applies it directly to the weights, separately from the gradient update.
*See also:* AdamW, Overfitting

**Weight mapping** · `5` · [05_pretraining §7](../notebooks/05_pretraining.ipynb)  
Matching each pretrained tensor to the right layer of our model. OpenAI's c_attn holds Q, K and V together (768 × 2304): split it in three. Its Conv1D layers store weights as (in, out), so transpose them for nn.Linear. The token embedding wte also fills out_head.
*See also:* Loading OpenAI's GPT-2 weights, Weight tying

**Weight tying** *(also: tied embeddings)* · `4` · [04_gpt_model §6](../notebooks/04_gpt_model.ipynb)  
Reusing the token embedding matrix as the output layer's weights. Both are 50,257 × 768. GPT-2 ties them, which is why it is '124M' instead of 163M. The book keeps them separate (it trains better in this small setting) but copies wte into both when loading GPT-2.
*See also:* Parameter count, Weight mapping

**Word2Vec** · `2` · [02_working_with_text §1](../notebooks/02_working_with_text.ipynb)  
An early method that learns word vectors from the words around them. Words that appear in similar contexts get nearby vectors. LLMs learn their embeddings as part of training instead of using a fixed pretrained table.
*See also:* Embedding

## Z

**Zero-shot and few-shot** · `1` · [01_understanding_llms §2](../notebooks/01_understanding_llms.ipynb)  
Solving a task from a description alone, or from a few examples in the prompt. Zero-shot: 'Translate to French: ...'. Few-shot: show two or three solved examples first. GPT-3 made few-shot prompting famous.
*See also:* Emergent behavior
