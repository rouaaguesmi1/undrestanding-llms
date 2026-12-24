# Tensor shapes: the whole book in one table

When something breaks, print `.shape`. Almost every bug in this book is a shape mismatch. Below: every tensor
on the way through GPT-2 small (124M), for a batch of `b` sequences of `n` tokens. The numbers in the last
column are for `b = 2`, `n = 4`. Notebook 04's "shape trace" cell prints the same thing live.

## The forward pass

| Step | Code | Shape | b = 2, n = 4 |
|---|---|---|---|
| token IDs | `tokenizer.encode(...)` | `(b, n)` int64 | (2, 4) |
| token embeddings | `tok_emb(ids)` | `(b, n, 768)` | (2, 4, 768) |
| positional embeddings | `pos_emb(torch.arange(n))` | `(n, 768)` | (4, 768) |
| sum (broadcast over batch) | `x = tok + pos` | `(b, n, 768)` | (2, 4, 768) |
| **in each of the 12 blocks:** | | | |
| layer norm | `norm1(x)` | `(b, n, 768)` | (2, 4, 768) |
| queries, keys, values | `W_query(x)`, ... | `(b, n, 768)` each | (2, 4, 768) |
| split into heads | `.view(b, n, 12, 64)` | `(b, n, heads, head_dim)` | (2, 4, 12, 64) |
| heads first | `.transpose(1, 2)` | `(b, heads, n, head_dim)` | (2, 12, 4, 64) |
| attention scores | `Q @ K.transpose(2, 3)` | `(b, heads, n, n)` | (2, 12, 4, 4) |
| mask, scale, softmax | `softmax(masked / 8)` | `(b, heads, n, n)` | (2, 12, 4, 4) |
| context per head | `weights @ V` | `(b, heads, n, head_dim)` | (2, 12, 4, 64) |
| heads back together | `.transpose(1, 2).contiguous().view(b, n, 768)` | `(b, n, 768)` | (2, 4, 768) |
| output projection | `out_proj(...)` | `(b, n, 768)` | (2, 4, 768) |
| shortcut | `x = x + drop(...)` | `(b, n, 768)` | (2, 4, 768) |
| feed-forward up | `Linear(768, 3072)` | `(b, n, 3072)` | (2, 4, 3072) |
| GELU | `GELU()` | `(b, n, 3072)` | (2, 4, 3072) |
| feed-forward down | `Linear(3072, 768)` | `(b, n, 768)` | (2, 4, 768) |
| shortcut | `x = x + drop(...)` | `(b, n, 768)` | (2, 4, 768) |
| **after the blocks:** | | | |
| final layer norm | `final_norm(x)` | `(b, n, 768)` | (2, 4, 768) |
| logits | `out_head(x)` | `(b, n, 50257)` | (2, 4, 50257) |
| last position only | `logits[:, -1, :]` | `(b, 50257)` | (2, 50257) |
| probabilities | `softmax(..., dim=-1)` | `(b, 50257)` | (2, 50257) |
| next token | `argmax(..., keepdim=True)` or `multinomial(probs, 1)` | `(b, 1)` | (2, 1) |
| appended | `torch.cat((idx, next), dim=1)` | `(b, n + 1)` | (2, 5) |

`√d_k = √64 = 8` is the scaling factor. The `(n, n)` score matrix per head is why attention's cost grows
with the square of the sequence length.

## The loss (chapter 5)

| | Shape | Chapter 5 batch |
|---|---|---|
| logits | `(b, n, 50257)` | (2, 256, 50257) |
| targets | `(b, n)` | (2, 256) |
| `logits.flatten(0, 1)` | `(b·n, 50257)` | (512, 50257) |
| `targets.flatten()` | `(b·n,)` | (512,) |
| `cross_entropy(...)` | scalar | 10.99 before training |

## Classification (chapter 6)

| | Shape | Spam example |
|---|---|---|
| padded messages | `(b, 120)` | (8, 120) |
| logits with the new head | `(b, 120, 2)` | (8, 120, 2) |
| last token | `(b, 2)` | (8, 2) |
| labels | `(b,)` | (8,) |

## Instruction batches (chapter 7)

`custom_collate_fn` pads each batch to its own longest sequence plus one, so `L` changes from batch to batch:
inputs `(b, L)`, targets `(b, L)` with −100 where the loss should ignore padding. The book's toy batch
`[[0, 1, 2, 3, 4], [5, 6], [7, 8, 9]]` becomes inputs `(3, 5)`:

```
inputs                          targets
[[0, 1, 2, 3, 4],               [[1, 2, 3, 4, 50256],
 [5, 6, 50256, 50256, 50256],    [6, 50256, -100, -100, -100],
 [7, 8, 9, 50256, 50256]]        [8, 9, 50256, -100, -100]]
```

## Weight shapes (what `state_dict()` shows)

`nn.Linear(in, out)` stores its weight as **(out, in)**. OpenAI's checkpoint stores (in, out), hence the
transposes when loading GPT-2.

| Parameter | Shape | Count |
|---|---|---|
| `tok_emb.weight` | (50257, 768) | 38,597,376 |
| `pos_emb.weight` | (1024, 768) | 786,432 |
| `trf_blocks[i].att.W_query.weight` (and `W_key`, `W_value`) | (768, 768) | 589,824 each |
| `trf_blocks[i].att.out_proj.weight` / `.bias` | (768, 768) / (768,) | 590,592 |
| `trf_blocks[i].ff.layers[0].weight` / `.bias` | (3072, 768) / (3072,) | 2,362,368 |
| `trf_blocks[i].ff.layers[2].weight` / `.bias` | (768, 3072) / (768,) | 2,360,064 |
| `trf_blocks[i].norm1.scale`, `.shift` (also `norm2`) | (768,) | 1,536 per norm |
| `final_norm.scale`, `.shift` | (768,) | 1,536 |
| `out_head.weight` | (50257, 768) | 38,597,376 |
| **total** | | **163,009,536** |

LoRA (appendix E) adds, next to each `(out, in)` weight, `A: (in, r)` and `B: (r, out)`:
`x (…, 768) @ A (768, 16) → (…, 16) @ B (16, 768) → (…, 768)`.

## Debugging checklist

1. **"mat1 and mat2 shapes cannot be multiplied"**: the last dimension of the left side must equal the first
   dimension of the right side. Check `d_in` and the `emb_dim` in your config.
2. **"index out of range in self"** (embedding): a token ID ≥ `vocab_size`, or a sequence longer than
   `context_length`. Crop with `idx[:, -context_size:]`.
3. **"view size is not compatible"**: you called `.view` after `.transpose`. Use `.contiguous().view(...)` or
   `.reshape(...)`.
4. **Loss is a weird number but nothing crashes**: check that you flattened logits and targets *consistently*
   and that targets are the inputs shifted by one, not the inputs themselves.
5. **Broadcasting silently did the wrong thing**: a `(b,)` tensor compared with `(b, V)`. Keep the
   dimension: `x[:, -1:]` instead of `x[:, -1]`, `keepdim=True` in reductions.
