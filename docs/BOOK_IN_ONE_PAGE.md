# The whole book on one page

*Build a Large Language Model (From Scratch)*, Sebastian Raschka (Manning, 2025), condensed. Each chapter:
the idea in one sentence, three things to remember, the number to know, and the one line of code that
captures it. Written in our own words; the [chapter summaries](summaries/) tell each chapter as one story, and the
notebooks in [`../notebooks`](../notebooks) expand every line.

**The book in one sentence:** a GPT is a stack of identical transformer blocks that turns token IDs into a
score for every possible next token; you build it, pretrain it to predict the next token, load OpenAI's
weights, and fine-tune it into a spam classifier and an instruction follower.

```
text → tokens → IDs → embeddings (+ positions) → 12 × [LayerNorm → masked multi-head attention → + shortcut
     → LayerNorm → feed-forward → + shortcut] → LayerNorm → linear head → logits → (loss | next token)
```

---

### Appendix A · PyTorch in an afternoon → [notebook 00](../notebooks/00_pytorch_primer.ipynb)
**In one sentence:** tensors hold the numbers, autograd computes the gradients, `nn.Module` organizes the
model, and the training loop is four lines.
- A tensor has a shape and a dtype; most LLM tensors are `(batch, tokens, features)`.
- `loss.backward()` fills `.grad` for every trainable parameter; `optimizer.step()` uses it.
- `model.eval()` turns dropout off; `torch.no_grad()` stops tracking gradients. Use both to evaluate.

**Number:** 2,213 parameters in the 50 → 30 → 20 → 3 example network.
**Code:** `optimizer.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); optimizer.step()`

### Chapter 1 · What an LLM is → [notebook 01](../notebooks/01_understanding_llms.ipynb)
**In one sentence:** an LLM is a deep neural network trained to predict the next token on enormous amounts
of text, first pretrained (expensive, unlabeled) and then fine-tuned (cheap, labeled).
- The transformer (2017) had an encoder and a decoder; BERT kept the encoder, GPT kept the decoder.
- Next-token prediction is self-supervised: the text provides its own labels.
- Abilities such as translation emerge without being trained explicitly.

**Number:** GPT-3 has 175 billion parameters, trained on 300 billion tokens.
**Code:** the notebook's bigram model, `counts[prev][next] += 1`, is already a (very small) language model.

### Chapter 2 · Text to tensors → [notebook 02](../notebooks/02_working_with_text.ipynb)
**In one sentence:** split text into tokens, map tokens to IDs, cut the ID sequence into input–target windows
shifted by one, and look up a trainable vector for every token and every position.
- Byte pair encoding merges frequent character pairs into subwords, so no word is ever unknown.
- The sliding window turns one text into many examples; the target is the input shifted by one token.
- Input embeddings = token embedding + positional embedding, shape `(batch, tokens, emb_dim)`.

**Number:** GPT-2's vocabulary has 50,257 tokens; `<|endoftext|>` is ID 50256.
**Code:** `x = tok_emb(ids) + pos_emb(torch.arange(ids.shape[1]))`

### Chapter 3 · Attention → [notebook 03](../notebooks/03_attention.ipynb)
**In one sentence:** each token builds its new vector as a weighted average of all (earlier) tokens' value
vectors, with weights from softmax-normalized query·key similarity.
- Score, scale by √d_k, mask the future with −∞, softmax, weighted sum of values.
- The causal mask stops a token from seeing the tokens it will be asked to predict.
- Multi-head attention runs several such mechanisms in parallel on 64-dimensional slices and mixes them.

**Number:** 12 heads × 64 dimensions = 768 in GPT-2 small.
**Code:** `softmax((Q @ K.transpose(-2, -1)).masked_fill(mask, -inf) / sqrt(d_k)) @ V`

### Chapter 4 · The GPT architecture → [notebook 04](../notebooks/04_gpt_model.ipynb)
**In one sentence:** wrap attention and a feed-forward network in layer norms, dropout and shortcut
connections to make a transformer block, stack 12 of them between the embeddings and a linear output head.
- Layer norm keeps each token's vector at mean 0 / variance 1; shortcuts keep gradients alive.
- The feed-forward network expands 768 → 3,072 → 768 with GELU in between.
- Generation repeats: run the model, take the last position's logits, pick a token, append.

**Number:** 163,009,536 parameters, or 124,412,160 with weight tying (that is GPT-2's "124M").
**Code:** `x = x + drop(att(norm1(x))); x = x + drop(ff(norm2(x)))`

### Chapter 5 · Pretraining → [notebook 05](../notebooks/05_pretraining.ipynb)
**In one sentence:** minimize the cross-entropy between the model's predictions and the actual next tokens,
watch training and validation loss, control randomness when generating, and load OpenAI's weights instead
of paying for real pretraining.
- Loss = average negative log probability of the correct next tokens; perplexity = e^loss.
- Temperature divides the logits (lower = safer); top-k keeps only the k most likely tokens.
- Loading GPT-2 needs `context_length=1024`, `qkv_bias=True` and a careful mapping of every tensor.

**Number:** an untrained model's loss is about ln(50,257) ≈ 10.8: uniform guessing.
**Code:** `F.cross_entropy(logits.flatten(0, 1), targets.flatten())`

### Chapter 6 · Fine-tuning for classification → [notebook 06](../notebooks/06_finetune_classification.ipynb)
**In one sentence:** replace the 50,257-way head with a 2-way head, freeze most of the network, and train on
labeled messages using the last token's output.
- Balance the classes, pad every message to the same length with `<|endoftext|>`.
- The last token is the only one that has attended to the whole message.
- Train on cross-entropy, report accuracy.

**Number:** 95.67% test accuracy (97.21% train, 97.32% validation) after 5 epochs.
**Code:** `model.out_head = nn.Linear(768, 2)`; `logits = model(x)[:, -1, :]`

### Chapter 7 · Fine-tuning to follow instructions → [notebook 07](../notebooks/07_finetune_instructions.ipynb)
**In one sentence:** format instruction–response pairs with a fixed prompt template, batch them with a collate
function that pads and masks, fine-tune the whole model, then let a stronger LLM grade the answers.
- Alpaca template: preamble, `### Instruction:`, optional `### Input:`, `### Response:`.
- Targets equal to −100 are ignored by the loss; one end-of-text token stays so the model learns to stop.
- LLM-as-a-judge (Llama 3 via Ollama) gives each test answer a score from 0 to 100.

**Number:** 1,100 examples (935 / 55 / 110); the book's GPT-2 medium averages 50.32.
**Code:** `targets[pad_positions[1:]] = -100`

### Appendix D · Better training loops → [notebook 08](../notebooks/08_training_loop_extras.ipynb)
**In one sentence:** warm the learning rate up linearly, decay it along a cosine, and clip the gradient norm
to 1 to keep training stable.

**Number:** 20% of the steps for warmup (27 of 135 in the example). **Code:**
`torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`

### Appendix E · LoRA → [notebook 09](../notebooks/09_lora.ipynb)
**In one sentence:** freeze every weight and learn a low-rank update `A·B` next to each linear layer, starting
from `B = 0`.

**Number:** 2,666,528 trainable parameters instead of 124 million; 98.00% test accuracy on the spam task.
**Code:** `return self.linear(x) + self.alpha * (x @ self.A @ self.B)`

---

## Seven threads that tie the chapters together

1. **Next-token prediction is everything.** The sliding window (ch. 2) creates its examples, causal attention
   (ch. 3) keeps it honest, the output head (ch. 4) makes the guess, cross-entropy (ch. 5) grades it, and
   instruction fine-tuning (ch. 7) is the same objective on different text.
2. **Shapes stay constant.** `(batch, tokens, 768)` enters and leaves every block. That is why blocks stack,
   and why the last position's vector can drive both generation (ch. 5) and classification (ch. 6). See
   [SHAPES.md](SHAPES.md).
3. **The last token sees everything.** Causal masking (ch. 3) is why generation reads the last position and
   why the classifier (ch. 6) uses it.
4. **`<|endoftext|>` wears three hats:** document separator (ch. 2), padding (ch. 6, 7), and the "stop" signal
   the instruction model learns (ch. 7).
5. **Cross-entropy appears three times**, on 50,257 classes (ch. 5), 2 classes (ch. 6) and with ignored
   positions (ch. 7). Same function, different targets.
6. **What trains:** all 124M weights (ch. 5, 7), one block plus a head (ch. 6), or tiny low-rank adapters
   (appendix E). Fine-tuning is mostly a decision about which parameters to unfreeze.
7. **Small data, real code.** Every loop in the book is the real thing, scaled down. Real pretraining
   changes the data and the hardware, not the ideas.
