"""The knowledge base behind the study tools: concepts (for search and the glossary) and cards (for the quiz).

Everything here is written in our own words. Numbers were checked against the book and against this repo's
code (see tests/). Each concept says where to study it: "03 §4" means notebook 03, section 4.

    CONCEPTS: id, ch, term, short, explain, why, aka, see, where
    CARDS:    ch, kind, q, a        (kind: recall | number | why | predict | bug | order)

Used by study/search.py, study/quiz.py and scripts/build_study_assets.py (glossary, Anki deck, website).
"""
from __future__ import annotations

import hashlib

CHAPTERS = {
    "1": ("Understanding large language models", "01_understanding_llms"),
    "2": ("Working with text data", "02_working_with_text"),
    "3": ("Coding attention mechanisms", "03_attention"),
    "4": ("Implementing a GPT model from scratch", "04_gpt_model"),
    "5": ("Pretraining on unlabeled data", "05_pretraining"),
    "6": ("Fine-tuning for classification", "06_finetune_classification"),
    "7": ("Fine-tuning to follow instructions", "07_finetune_instructions"),
    "A": ("Appendix A: Introduction to PyTorch", "00_pytorch_primer"),
    "D": ("Appendix D: Bells and whistles for the training loop", "08_training_loop_extras"),
    "E": ("Appendix E: Parameter-efficient fine-tuning with LoRA", "09_lora"),
    "X": ("Beyond the book: what changed after GPT-2", None),
}
CHAPTER_ORDER = ["A", "1", "2", "3", "4", "5", "6", "7", "D", "E", "X"]


def _c(id, ch, term, short, explain, why="", aka=(), see=(), where=""):
    return {"id": id, "ch": ch, "term": term, "short": short, "explain": explain, "why": why,
            "aka": list(aka), "see": list(see), "where": where}


CONCEPTS = [
    # ------------------------------------------------------------------ Appendix A: PyTorch
    _c("pytorch", "A", "PyTorch", "A Python library for tensors, automatic differentiation and neural networks.",
       "Three parts matter for this book: a tensor library (like NumPy, but it can run on GPUs), autograd (computes "
       "gradients automatically) and torch.nn (building blocks for models, losses and optimizers).",
       "Every line of the book's code is PyTorch.", see=("tensor", "autograd", "nn_module"), where="00 §1"),
    _c("tensor", "A", "Tensor", "An n-dimensional array of numbers with a shape and a data type.",
       "Rank 0 is a scalar, rank 1 a vector, rank 2 a matrix, rank 3+ a higher-order tensor. In an LLM almost "
       "everything is a tensor of shape (batch, tokens, features). Integers default to int64 and floats to "
       "float32.", "Reading shapes is the single most useful debugging skill in this book.",
       aka=("array",), see=("dtype", "view_reshape"), where="00 §1"),
    _c("dtype", "A", "Data type (dtype)", "The number format of a tensor, such as float32 or int64.",
       "Token IDs are int64, weights and activations float32 by default. Lower precision (bfloat16, float16) "
       "halves memory and speeds up GPUs. Convert with .to(torch.float32).",
       "A float32 parameter takes 4 bytes; that is how the book gets 621.83 MB for 163M parameters.",
       see=("model_memory",), where="00 §1"),
    _c("view_reshape", "A", "view vs reshape", "Two ways to change a tensor's shape without changing its data.",
       ".view needs the data to be contiguous in memory; .reshape works always (copying if needed). Multi-head "
       "attention uses .view to split 768 features into 12 heads of 64.", see=("view_transpose",), where="00 §1"),
    _c("matmul", "A", "Matrix multiplication (@)", "The core operation of neural networks: rows times columns.",
       "A @ B needs A's last dimension to equal B's second-to-last. With batches, PyTorch multiplies the last two "
       "dimensions and broadcasts the rest. Attention scores are queries @ keys.transpose(...).",
       aka=("dot product", "@"), see=("dot_product",), where="00 §1"),
    _c("computation_graph", "A", "Computation graph", "The record PyTorch keeps of every operation in a forward pass.",
       "Each result remembers how it was computed. That record is what autograd walks backwards to compute "
       "gradients. Inside torch.no_grad() no graph is built, which saves memory during evaluation.",
       see=("autograd", "no_grad"), where="00 §2"),
    _c("autograd", "A", "Autograd", "PyTorch's automatic differentiation: it computes gradients for you.",
       "Call loss.backward() and every tensor with requires_grad=True gets a .grad holding ∂loss/∂tensor, "
       "computed with the chain rule along the computation graph (backpropagation).",
       "Without it you would derive and code the gradient of 124M parameters by hand.",
       aka=("backpropagation", "backward", "gradient"), see=("computation_graph", "training_loop"), where="00 §2"),
    _c("nn_module", "A", "nn.Module", "The base class for every model and layer in PyTorch.",
       "Define layers in __init__ and the computation in forward. Modules nest (a GPTModel contains "
       "TransformerBlocks, which contain MultiHeadAttention…), and .parameters() finds all trainable weights.",
       see=("parameters",), where="00 §3"),
    _c("parameters", "A", "Parameters (weights)", "The trainable numbers of a model.",
       "Count them with sum(p.numel() for p in model.parameters() if p.requires_grad). The appendix A example "
       "network (50 → 30 → 20 → 3) has 2,213. GPT-2 small has 124 million.", aka=("weights",),
       see=("param_count",), where="00 §3"),
    _c("logits", "A", "Logits", "The raw, unnormalized outputs of the last layer.",
       "Softmax turns logits into probabilities. PyTorch's cross_entropy expects logits (it applies log-softmax "
       "itself, which is numerically safer). A GPT outputs 50,257 logits per position, one per vocabulary token.",
       see=("softmax", "cross_entropy"), where="00 §3"),
    _c("dataset_dataloader", "A", "Dataset and DataLoader",
       "Dataset says what one example is (__getitem__, __len__); DataLoader batches, shuffles and loads them.",
       "Options used throughout the book: batch_size, shuffle (training only), drop_last (avoid a tiny last batch) "
       "and num_workers (parallel loading processes; 0 is safest in notebooks).",
       aka=("DataLoader",), see=("sliding_window", "collate"), where="00 §4"),
    _c("training_loop", "A", "Training loop",
       "Repeat: zero the gradients, compute the loss, backpropagate, update the weights.",
       "optimizer.zero_grad() → loss = ... → loss.backward() → optimizer.step(). Every training function in the "
       "book (chapters 5, 6, 7, appendix D) is this loop plus bookkeeping.",
       "Same four lines from a toy network to GPT-2.", see=("autograd", "adamw"), where="00 §5"),
    _c("train_eval_mode", "A", "model.train() and model.eval()",
       "Switch layers that behave differently in training, mainly dropout.",
       "train() turns dropout on; eval() turns it off for deterministic evaluation and generation. This is "
       "separate from torch.no_grad(), which stops gradient tracking.", see=("dropout", "no_grad"), where="00 §5"),
    _c("no_grad", "A", "torch.no_grad()", "A context in which PyTorch does not build a computation graph.",
       "Use it for evaluation and generation: less memory, faster. It does not switch off dropout; that is "
       "model.eval().", see=("train_eval_mode",), where="00 §5"),
    _c("state_dict", "A", "state_dict", "A dictionary of a model's (or optimizer's) tensors, used to save and load.",
       "torch.save(model.state_dict(), path), then model.load_state_dict(torch.load(path)). Saving the optimizer's "
       "state_dict too lets you resume training exactly.", see=("optimizer_state",), where="00 §6"),
    _c("device", "A", "Device (CPU, CUDA, MPS)", "Where tensors live and computations run.",
       "Move the model and every batch with .to(device). Tensors on different devices cannot be combined. "
       "Apple Silicon uses 'mps'. Multi-GPU training uses DistributedDataParallel (DDP).",
       aka=("GPU", "cuda", "mps"), see=("ddp",), where="00 §7"),
    _c("ddp", "A", "DistributedDataParallel (DDP)", "PyTorch's way to train one model on several GPUs.",
       "Each GPU holds a copy of the model and processes a different slice of the data; gradients are averaged "
       "across GPUs after each backward pass.", see=("device",), where="00 §7"),

    # ------------------------------------------------------------------ Chapter 1
    _c("llm", "1", "Large language model (LLM)",
       "A deep neural network trained on huge amounts of text to predict the next token.",
       "'Large' means many parameters (GPT-3: 175 billion) and much data (hundreds of billions of tokens). "
       "Answering, translating and summarizing all come out of repeatedly predicting the next token.",
       "It is the object the whole book builds, piece by piece.", aka=("language model",),
       see=("next_token", "transformer", "pretraining"), where="01 §1"),
    _c("ai_hierarchy", "1", "AI ⊃ machine learning ⊃ deep learning ⊃ LLMs",
       "LLMs are deep learning models, a kind of machine learning, which is one approach to AI.",
       "Machine learning learns rules from data instead of hand-coding them; deep learning uses neural networks "
       "with many layers; LLMs are deep networks for text. Generative AI overlaps with all of them.",
       see=("llm",), where="01 §1"),
    _c("next_token", "1", "Next-token prediction", "The single training task of a GPT: guess the next token.",
       "Given 'Every effort moves you', predict 'forward'. Repeating this over billions of sentences forces the "
       "model to learn grammar, facts and patterns of reasoning present in the text.",
       "It needs no human labels, which is why LLMs can learn from the whole internet.",
       aka=("next-word prediction", "language modeling"), see=("self_supervised", "autoregressive"), where="01 §5"),
    _c("self_supervised", "1", "Self-supervised learning", "Learning where the labels come from the data itself.",
       "In next-token prediction, each token's label is simply the token that follows it in the text. No one has "
       "to annotate anything.", see=("next_token",), where="01 §4"),
    _c("autoregressive", "1", "Autoregressive generation", "Producing text one token at a time, feeding each output back in.",
       "Generate a token, append it to the input, run the model again. GPT text generation (chapter 4's "
       "generate_text_simple) works exactly like this.", see=("greedy_decoding", "next_token"), where="04 §7"),
    _c("transformer", "1", "Transformer", "The architecture behind modern LLMs (Vaswani et al., 2017).",
       "Built for machine translation, it had an encoder (reads the input) and a decoder (writes the output). "
       "Its key ingredient is self-attention, which lets every token look at every other token.",
       "GPT, BERT, Llama, Qwen: all transformers.", aka=("Attention Is All You Need",),
       see=("encoder_only", "decoder_only", "self_attention"), where="01 §2"),
    _c("encoder_only", "1", "Encoder-only model (BERT)", "A transformer trained to fill in masked words.",
       "BERT reads the whole sentence in both directions and predicts hidden words. It is strong at understanding "
       "tasks such as classification, not at generating text.", aka=("BERT",), see=("decoder_only",),
       where="01 §2"),
    _c("decoder_only", "1", "Decoder-only model (GPT)", "A transformer trained to predict the next word.",
       "GPT keeps only the decoder half of the original transformer, with causal attention (no peeking at future "
       "tokens). Simple, scalable, and good at generating text.", aka=("GPT",),
       see=("encoder_only", "causal_attention"), where="01 §2"),
    _c("pretraining", "1", "Pretraining", "The first, expensive training stage on large unlabeled text.",
       "Produces a base (foundation) model that can complete text. GPT-3's pretraining was estimated at $4.6 "
       "million of compute; chapter 5 does a tiny version on one short story.",
       see=("finetuning", "foundation_model"), where="01 §4"),
    _c("foundation_model", "1", "Base / foundation model", "A pretrained LLM before any fine-tuning.",
       "It continues text rather than following instructions. Fine-tuning adapts it to a task (chapter 6) or to "
       "following instructions (chapter 7).", aka=("base model",), see=("pretraining", "finetuning"),
       where="01 §4"),
    _c("finetuning", "1", "Fine-tuning", "Further training of a pretrained model on a smaller, labeled dataset.",
       "Two flavours in the book: classification fine-tuning (output a class label, chapter 6) and instruction "
       "fine-tuning (follow instructions, chapter 7).", see=("classification_finetuning", "instruction_finetuning"),
       where="01 §4"),
    _c("emergent", "1", "Emergent behavior", "Abilities a model shows without being trained for them explicitly.",
       "GPT models trained only on next-word prediction can translate, summarize or answer questions, because "
       "such patterns appear in their training text.", see=("next_token",), where="01 §2"),
    _c("zero_few_shot", "1", "Zero-shot and few-shot", "Solving a task from a description alone, or from a few examples in the prompt.",
       "Zero-shot: 'Translate to French: ...'. Few-shot: show two or three solved examples first. GPT-3 made "
       "few-shot prompting famous.", see=("emergent",), where="01 §2"),
    _c("gpt3_data", "1", "GPT-3's training data", "300 billion tokens sampled from a 499-billion-token mix.",
       "CommonCrawl (filtered) 410B tokens, WebText2 19B, Books1 12B, Books2 55B, Wikipedia 3B. GPT-3 has 175B "
       "parameters and 96 transformer layers.", see=("pretraining",), where="01 §3"),
    _c("three_stages", "1", "The book's three stages", "Build the LLM, pretrain it, fine-tune it.",
       "Stage 1: data preparation and sampling, attention, architecture (chapters 2–4). Stage 2: training loop, "
       "evaluation, loading pretrained weights (chapter 5). Stage 3: fine-tuning into a classifier and an "
       "assistant (chapters 6–7).", "It is the map the whole repo follows.", see=("pretraining", "finetuning"),
       where="01 §4"),
    _c("bigram", "1", "Bigram model (mini project)", "The simplest language model: next character from the current one.",
       "Count which character follows which, turn counts into probabilities, sample. It shares the GPT's "
       "objective (next-token prediction) and loss (cross-entropy) but sees only one token of context.",
       "A 20-line baseline that makes perplexity concrete.", see=("perplexity",), where="01 §5"),

    # ------------------------------------------------------------------ Chapter 2
    _c("embedding", "2", "Embedding", "A vector of numbers that represents a discrete item such as a token.",
       "Neural networks compute with continuous numbers, so each token ID is mapped to a trainable vector (768 "
       "numbers in GPT-2 small, 12,288 in GPT-3). Similar tokens end up with similar vectors.",
       aka=("vector",), see=("token_embedding", "word2vec"), where="02 §1"),
    _c("word2vec", "2", "Word2Vec", "An early method that learns word vectors from the words around them.",
       "Words that appear in similar contexts get nearby vectors. LLMs learn their embeddings as part of training "
       "instead of using a fixed pretrained table.", see=("embedding",), where="02 §1"),
    _c("tokenization", "2", "Tokenization", "Splitting text into tokens: words, subwords or punctuation.",
       "Chapter 2's first tokenizer splits on whitespace and punctuation with a regular expression. GPT-2 uses "
       "byte pair encoding instead.", see=("bpe", "vocabulary"), where="02 §2"),
    _c("vocabulary", "2", "Vocabulary", "A mapping from every known token to an integer ID.",
       "Built by sorting the unique tokens of a text. The Verdict gives 1,130 tokens; adding <|endoftext|> (1130) "
       "and <|unk|> (1131) makes 1,132. GPT-2's BPE vocabulary has 50,257 entries.",
       aka=("vocab",), see=("token_id", "special_tokens"), where="02 §3"),
    _c("token_id", "2", "Token ID", "The integer that stands for a token.",
       "encode() turns text into IDs; decode() turns IDs back into text. IDs are indexes into the embedding "
       "table.", see=("vocabulary", "token_embedding"), where="02 §3"),
    _c("special_tokens", "2", "Special tokens", "Tokens with a reserved meaning, such as <|endoftext|> and <|unk|>.",
       "<|unk|> replaces unknown words (chapter 2's V2 tokenizer); <|endoftext|> separates documents. Other "
       "models use [BOS], [EOS], [PAD]. GPT-2 uses only <|endoftext|> (ID 50256), also as padding.",
       aka=("<|endoftext|>", "<|unk|>", "endoftext"), see=("padding",), where="02 §4"),
    _c("bpe", "2", "Byte pair encoding (BPE)", "A subword tokenizer built by repeatedly merging the most frequent pair.",
       "Start with single bytes (characters). Count adjacent pairs, merge the most frequent into a new token, "
       "repeat until the vocabulary is big enough. Frequent words become one token, rare words split into pieces.",
       "No word is ever unknown, and the vocabulary stays a fixed size (50,257 for GPT-2).",
       aka=("byte pair encoding", "subword"), see=("tiktoken", "tokenization"), where="02 §5"),
    _c("tiktoken", "2", "tiktoken", "OpenAI's fast BPE tokenizer library.",
       "tiktoken.get_encoding('gpt2') gives GPT-2's tokenizer. encode(text, allowed_special={'<|endoftext|>'}) "
       "returns IDs; decode(ids) returns text.", see=("bpe",), where="02 §5"),
    _c("sliding_window", "2", "Sliding window sampling", "Cutting a long token sequence into overlapping input–target pairs.",
       "Take max_length tokens as input; the target is the same window shifted one token to the right, so every "
       "position has its own 'next token' to predict. Move the window by stride tokens.",
       "This is how one story becomes thousands of training examples.", aka=("input-target pairs",),
       see=("max_length_stride", "next_token"), where="02 §6"),
    _c("max_length_stride", "2", "max_length and stride", "Window size and step size of the sliding window.",
       "max_length = tokens per input (256 in chapter 5). stride = how far the window moves. stride = max_length "
       "means no overlap (each token used once); a smaller stride creates overlapping, more correlated examples.",
       see=("sliding_window",), where="02 §6"),
    _c("token_embedding", "2", "Token embedding layer", "nn.Embedding(vocab_size, emb_dim): a trainable lookup table.",
       "Row i is the vector of token i. A lookup gives the same result as multiplying a one-hot vector by the "
       "weight matrix, only much faster.", aka=("nn.Embedding", "tok_emb", "wte"),
       see=("embedding", "positional_embedding", "weight_tying"), where="02 §7"),
    _c("positional_embedding", "2", "Positional embedding", "A vector added to each token embedding to encode its position.",
       "Self-attention has no built-in notion of order, so position must be added. GPT uses learned absolute "
       "positional embeddings: nn.Embedding(context_length, emb_dim), one row per position.",
       aka=("pos_emb", "wpe", "position"), see=("absolute_relative", "rope"), where="02 §8"),
    _c("absolute_relative", "2", "Absolute vs relative positions", "Encode 'which position' vs 'how far apart'.",
       "Absolute embeddings give every index its own vector (GPT-2). Relative schemes encode distances between "
       "tokens; most modern LLMs use RoPE, a relative scheme applied inside attention.",
       see=("positional_embedding", "rope"), where="02 §8"),
    _c("input_embeddings", "2", "Input embeddings", "Token embeddings + positional embeddings: the model's real input.",
       "Shape (batch, tokens, emb_dim), e.g. (8, 4, 256) in the chapter 2 example. The (tokens, emb_dim) "
       "positional part broadcasts over the batch.", see=("token_embedding", "positional_embedding"),
       where="02 §8"),
    _c("the_verdict", "2", "The Verdict", "Edith Wharton's 1908 short story, the book's tiny training text.",
       "20,479 characters; 5,145 tokens with GPT-2's tokenizer (4,690 with chapter 2's simple tokenizer). It is "
       "in the public domain.", see=("train_val_split",), where="02 §2"),

    # ------------------------------------------------------------------ Chapter 3
    _c("long_sequences", "3", "The problem with long sequences", "Older encoder–decoder RNNs squeezed a whole sentence into one hidden state.",
       "The decoder only saw that single compressed state, so information from early words faded in long inputs. "
       "Bahdanau attention (2014) let the decoder look back at every input position.",
       see=("self_attention",), where="03 §1"),
    _c("self_attention", "3", "Self-attention", "Every token builds its new representation from a weighted mix of all tokens in the same sequence.",
       "For each token: score how relevant every token is, turn the scores into weights with softmax, and take "
       "the weighted sum. 'Self' means queries, keys and values all come from the same sequence.",
       "It is the engine of the transformer.", aka=("attention",),
       see=("attention_scores", "attention_weights", "context_vector", "qkv"), where="03 §2"),
    _c("dot_product", "3", "Dot product", "Multiply two vectors element by element and add: a similarity score.",
       "Large when the vectors point the same way, near zero when unrelated, negative when opposed. Attention "
       "scores are dot products between a query and each key.", see=("attention_scores",), where="03 §2"),
    _c("attention_scores", "3", "Attention scores", "Raw relevance numbers: query · key for every pair of tokens.",
       "For n tokens this is an n × n matrix: inputs @ inputs.T without trainable weights, queries @ keys.T with "
       "them.", aka=("omega", "ω"), see=("attention_weights",), where="03 §2"),
    _c("softmax", "3", "Softmax", "Turns numbers into positive weights that sum to 1: exp(x) / Σ exp(x).",
       "Better than dividing by the sum: it handles negative and extreme values and gives well-behaved gradients. "
       "Applied row by row (dim=-1) to attention scores, and to logits to get next-token probabilities.",
       see=("attention_weights", "temperature"), where="03 §2"),
    _c("attention_weights", "3", "Attention weights", "Softmax-normalized scores: how much each token attends to each other token.",
       "Each row sums to 1. In the book's example, 'journey' gives the largest weights to itself (0.2379) and "
       "'starts' (0.2333).", aka=("alpha", "α"), see=("context_vector",), where="03 §2"),
    _c("context_vector", "3", "Context vector", "The weighted sum of value vectors: a token's attention output.",
       "An enriched embedding that mixes in information from the other tokens. For 'journey' in the book's "
       "6-token example (no trainable weights): [0.4419, 0.6515, 0.5683].", aka=("z",),
       see=("self_attention",), where="03 §2"),
    _c("qkv", "3", "Query, key, value", "Three learned projections of every token.",
       "Query: what this token is looking for. Key: what each token offers for matching. Value: the content "
       "that actually gets mixed. Computed as x @ W_query, x @ W_key, x @ W_value.",
       "Separate roles let a token match on one aspect but pass along another.",
       aka=("Q K V", "W_query", "W_key", "W_value"), see=("scaled_dot_product",), where="03 §3"),
    _c("scaled_dot_product", "3", "Scaled dot-product attention", "softmax(Q Kᵀ / √d_k) V.",
       "Dividing by the square root of the key dimension keeps the scores' spread near 1. Without it, scores grow "
       "with dimension, softmax becomes nearly one-hot and gradients vanish.",
       aka=("sqrt d_k", "√d_k", "scaling"), see=("qkv", "softmax"), where="03 §3"),
    _c("selfattention_v1_v2", "3", "SelfAttention_v1 vs v2", "Same math; v2 uses nn.Linear instead of raw nn.Parameter.",
       "nn.Linear brings a better default weight initialization and optional bias (qkv_bias). Copying v2's "
       "weights into v1 (transposed) gives identical outputs.", see=("qkv",), where="03 §3"),
    _c("causal_attention", "3", "Causal (masked) attention", "Each token may attend only to itself and earlier tokens.",
       "During next-token training the model must not see the answer, so attention to future positions is "
       "masked out. The weight matrix becomes lower-triangular.", "Without it, training is cheating.",
       aka=("masked attention", "causal mask"), see=("mask_inf", "decoder_only"), where="03 §4"),
    _c("mask_inf", "3", "Masking with −∞", "Set future scores to −∞ before softmax so their weights become exactly 0.",
       "e^(−∞) = 0, and the remaining weights still sum to 1. The alternative (zero the upper triangle after "
       "softmax, then renormalize each row) gives the same result with more work.",
       aka=("masked_fill", "-inf", "triu"), see=("causal_attention",), where="03 §4"),
    _c("dropout", "3", "Dropout", "Randomly zeroing a fraction of values during training to reduce overfitting.",
       "Kept values are scaled by 1 / (1 − p) so the expected total stays the same. Used on attention weights, "
       "embeddings and residual branches (GPT-2: p = 0.1). Disabled by model.eval().",
       aka=("drop_rate",), see=("train_eval_mode",), where="03 §4"),
    _c("register_buffer", "3", "register_buffer", "Stores a non-trainable tensor (the causal mask) inside a module.",
       "Buffers move with model.to(device) and are saved in the state_dict, but the optimizer ignores them.",
       see=("causal_attention", "device"), where="03 §4"),
    _c("multi_head", "3", "Multi-head attention", "Several attention mechanisms run in parallel, then combined.",
       "Each head has its own Q, K, V projections and can focus on a different kind of relationship. Head "
       "outputs are concatenated and passed through out_proj. GPT-2 small: 12 heads of 64 dimensions.",
       aka=("MHA", "heads"), see=("head_dim", "view_transpose", "out_proj"), where="03 §5"),
    _c("head_dim", "3", "Head dimension", "d_out / num_heads: the size of each head's queries, keys and values.",
       "768 / 12 = 64 in GPT-2 small. The heads together still produce 768 features.", see=("multi_head",),
       where="03 §5"),
    _c("view_transpose", "3", "Splitting heads with view + transpose", "Reshape (b, n, d_out) into (b, heads, n, head_dim).",
       "One big projection computes all heads at once; .view splits the last dimension and .transpose(1, 2) "
       "moves heads before tokens so each head does its own attention in one batched matmul.",
       "One matrix multiply instead of a Python loop over heads: that is the efficiency win over the wrapper.",
       see=("multi_head", "view_reshape"), where="03 §5"),
    _c("out_proj", "3", "Output projection (out_proj)", "A Linear layer applied after concatenating the heads.",
       "Mixes the heads' outputs together. Not strictly required, but used in GPT-2 and most LLMs.",
       see=("multi_head",), where="03 §5"),

    # ------------------------------------------------------------------ Chapter 4
    _c("gpt_config", "4", "GPT_CONFIG_124M", "The settings of GPT-2 small.",
       "vocab_size 50257, context_length 1024, emb_dim 768, n_heads 12, n_layers 12, drop_rate 0.1, qkv_bias "
       "False (True when loading OpenAI's weights). Chapter 5 trains with context_length 256.",
       aka=("config", "hyperparameters"), see=("gpt2_sizes",), where="04 §1"),
    _c("layer_norm", "4", "Layer normalization", "Rescales each token's vector to mean 0 and variance 1, then applies a learned scale and shift.",
       "Computed across the 768 features of each token separately: (x − mean) / sqrt(var + eps) · scale + shift. "
       "Keeps activations in a stable range so deep networks train reliably.",
       aka=("LayerNorm", "norm1", "norm2", "final_norm"), see=("batch_vs_layer_norm", "rmsnorm", "pre_ln"),
       where="04 §2"),
    _c("batch_vs_layer_norm", "4", "Batch norm vs layer norm", "Normalize across the batch vs within each example.",
       "Batch norm depends on the other examples in the batch, which breaks down for small or varying batch "
       "sizes. Layer norm treats every token on its own, so it behaves the same for any batch size.",
       see=("layer_norm",), where="04 §2"),
    _c("gelu", "4", "GELU", "A smooth activation function: x · Φ(x), usually computed with a tanh approximation.",
       "Like ReLU for large positive or negative inputs, but smooth around zero and slightly negative for small "
       "negative inputs, so those neurons still receive gradients.", aka=("activation",),
       see=("feed_forward", "swiglu"), where="04 §3"),
    _c("feed_forward", "4", "Feed-forward network", "Linear(768 → 3072) → GELU → Linear(3072 → 768), applied to each token.",
       "Expands to 4× the embedding size, applies the nonlinearity, projects back. 4,722,432 parameters per "
       "block in GPT-2 small: about two thirds of each block.", aka=("FFN", "MLP", "ff"),
       see=("gelu", "transformer_block"), where="04 §3"),
    _c("shortcut", "4", "Shortcut (residual) connection", "Add a layer's input to its output: x + f(x).",
       "Gives gradients a direct path back through the network. In the book's 5-layer demo the first layer's "
       "mean gradient is 0.2217 with shortcuts and 0.0002 without.", "Deep stacks (12 to 100+ blocks) would "
       "barely train without it.", aka=("residual", "skip connection"), see=("vanishing_gradient",),
       where="04 §4"),
    _c("vanishing_gradient", "4", "Vanishing gradients", "Gradients shrinking toward zero as they flow back through many layers.",
       "Then the early layers barely learn. Shortcut connections and normalization are the standard cures.",
       see=("shortcut",), where="04 §4"),
    _c("transformer_block", "4", "Transformer block", "Attention and feed-forward, each wrapped in layer norm, dropout and a shortcut.",
       "x = x + drop(att(norm1(x))); x = x + drop(ff(norm2(x))). Input and output shapes are identical, "
       "(batch, tokens, 768), which is why 12 blocks can be stacked.", aka=("TransformerBlock", "trf_blocks"),
       see=("pre_ln", "multi_head", "feed_forward"), where="04 §5"),
    _c("pre_ln", "4", "Pre-LayerNorm", "Normalizing before attention and feed-forward, inside the residual branch.",
       "GPT-2 does this; the original 2017 transformer normalized after the addition (post-LN). Pre-LN trains "
       "more stably, especially in deep models.", see=("transformer_block", "layer_norm"), where="04 §5"),
    _c("gpt_model", "4", "GPTModel", "The full model: embeddings → 12 blocks → final norm → output head.",
       "tok_emb(ids) + pos_emb(positions) → drop_emb → trf_blocks → final_norm → out_head. The output is "
       "(batch, tokens, 50257) logits: a score for every possible next token at every position.",
       aka=("GPT", "architecture"), see=("transformer_block", "logits", "param_count"), where="04 §6"),
    _c("param_count", "4", "Parameter count", "163,009,536 for the book's GPTModel; 124,412,160 with weight tying.",
       "Token embeddings 38.6M, positional 0.8M, 12 blocks × 7.09M (attention 2,360,064 + feed-forward 4,722,432 "
       "+ norms 3,072) = 85.0M, final norm 1,536, output head 38.6M.", aka=("124M", "163M"),
       see=("weight_tying", "model_memory"), where="04 §6"),
    _c("weight_tying", "4", "Weight tying", "Reusing the token embedding matrix as the output layer's weights.",
       "Both are 50,257 × 768. GPT-2 ties them, which is why it is '124M' instead of 163M. The book keeps them "
       "separate (it trains better in this small setting) but copies wte into both when loading GPT-2.",
       aka=("tied embeddings",), see=("param_count", "weight_mapping"), where="04 §6"),
    _c("model_memory", "4", "Model memory", "Parameters × bytes per parameter: 163M × 4 bytes ≈ 621.83 MB in float32.",
       "Training needs several times more (gradients, optimizer state, activations). bfloat16 halves the weights' "
       "memory.", see=("dtype", "param_count"), where="04 §6"),
    _c("greedy_decoding", "4", "Greedy decoding", "Always pick the most likely next token (argmax).",
       "Deterministic and often repetitive. No softmax needed: the largest logit is also the largest probability.",
       aka=("argmax", "generate_text_simple"), see=("temperature", "top_k"), where="04 §7"),
    _c("context_crop", "4", "Cropping to the context length", "Feed the model only the last context_length tokens.",
       "The positional embedding table has context_length rows (1024 for GPT-2), so longer inputs cannot be "
       "embedded. idx[:, -context_size:] keeps the most recent tokens.", aka=("context window",),
       see=("positional_embedding",), where="04 §7"),
    _c("gpt2_sizes", "4", "GPT-2 sizes", "small 124M, medium 355M, large 774M, XL 1558M.",
       "emb_dim / layers / heads: small 768/12/12, medium 1024/24/16, large 1280/36/20, XL 1600/48/25. All share "
       "the vocabulary (50,257) and context length (1,024).", see=("gpt_config",), where="04 §6"),

    # ------------------------------------------------------------------ Chapter 5
    _c("cross_entropy", "5", "Cross-entropy loss", "The average negative log probability the model gives to the correct next tokens.",
       "Logits → softmax → probability of each target token → log → mean → negate. In PyTorch: "
       "cross_entropy(logits.flatten(0, 1), targets.flatten()). Lower is better; 0 means certain and correct.",
       aka=("loss", "negative log likelihood", "NLL"), see=("perplexity", "logits"), where="05 §2"),
    _c("perplexity", "5", "Perplexity", "exp(cross-entropy): roughly how many tokens the model is choosing between.",
       "An untrained GPT has perplexity about the vocabulary size (the book's example: 48,725.8, i.e. "
       "exp(10.794)). Perplexity 1 would mean perfect certainty.", see=("cross_entropy",), where="05 §2"),
    _c("random_baseline", "5", "The random-guess loss", "ln(50,257) ≈ 10.82: the loss of a model that spreads probability evenly.",
       "An untrained GPT starts near it (10.99 on The Verdict). Anything much below shows the model has learned "
       "something.", see=("cross_entropy",), where="05 §2"),
    _c("train_val_split", "5", "Training and validation split", "90% of the text to train, 10% held out to check generalization.",
       "With 256-token windows and batch size 2, The Verdict gives 9 training batches and 1 validation batch. "
       "Validation loss tells you whether the model learns patterns or memorizes.",
       see=("overfitting", "the_verdict"), where="05 §3"),
    _c("adamw", "5", "AdamW", "Adam with decoupled weight decay: the standard optimizer for LLMs.",
       "Keeps running averages of each parameter's gradient (and squared gradient) to adapt the step size per "
       "parameter. Chapter 5: lr 0.0004, weight_decay 0.1.", aka=("optimizer", "Adam"),
       see=("weight_decay", "optimizer_state"), where="05 §4"),
    _c("weight_decay", "5", "Weight decay", "Shrinking weights slightly at every step to discourage large values.",
       "A regularizer. AdamW applies it directly to the weights, separately from the gradient update.",
       see=("adamw", "overfitting"), where="05 §4"),
    _c("overfitting", "5", "Overfitting", "Doing well on training data but not on new data.",
       "In chapter 5, training loss falls below 1 while validation loss stays near 6.5, and the model recites "
       "passages of the story. Expected with 5,145 tokens and 10 epochs.", aka=("memorization",),
       see=("train_val_split",), where="05 §4"),
    _c("temperature", "5", "Temperature", "Divide the logits by T before softmax to control randomness.",
       "T < 1 sharpens the distribution (safer, more repetitive); T > 1 flattens it (more diverse, more "
       "nonsense). T → 0 approaches greedy decoding.", see=("top_k", "multinomial"), where="05 §5"),
    _c("top_k", "5", "Top-k sampling", "Keep only the k most likely tokens; set the rest to −∞ before sampling.",
       "Removes the long tail of unlikely tokens while keeping variety among plausible ones. k = 1 equals greedy "
       "decoding.", see=("temperature",), where="05 §5"),
    _c("multinomial", "5", "Multinomial sampling", "Draw the next token at random according to its probability.",
       "torch.multinomial(probs, num_samples=1). In the book's 1,000-draw experiment 'forward' comes up 582 "
       "times, 'toward' 343, 'closer' 73 and 'pizza' never.", see=("temperature",), where="05 §5"),
    _c("generate", "5", "generate()", "Chapter 5's generation loop with temperature, top-k and an end token.",
       "Crop the context → logits of the last position → top-k filter → divide by temperature → softmax → sample "
       "(or argmax when temperature is 0) → append; stop early at eos_id.", see=("temperature", "top_k"),
       where="05 §5"),
    _c("optimizer_state", "5", "Saving the optimizer state", "Store the optimizer's state_dict along with the model's.",
       "AdamW keeps two running averages per parameter. Resuming without them restarts its adaptive step sizes "
       "and changes how training continues.", see=("state_dict", "adamw"), where="05 §6"),
    _c("gpt2_weights", "5", "Loading OpenAI's GPT-2 weights", "Copy the published weights into our GPTModel.",
       "Requires context_length 1024 and qkv_bias True. The repo downloads them as one safetensors file "
       "(548 MB for 124M) instead of the book's TensorFlow checkpoint.", aka=("pretrained weights", "safetensors"),
       see=("weight_mapping",), where="05 §7"),
    _c("weight_mapping", "5", "Weight mapping", "Matching each pretrained tensor to the right layer of our model.",
       "OpenAI's c_attn holds Q, K and V together (768 × 2304): split it in three. Its Conv1D layers store "
       "weights as (in, out), so transpose them for nn.Linear. The token embedding wte also fills out_head.",
       see=("gpt2_weights", "weight_tying"), where="05 §7"),
    _c("pretraining_cost", "5", "The cost of real pretraining", "Llama 2 7B: 184,320 A100 GPU hours, 2 trillion tokens, about $690,000.",
       "Which is why the book pretrains on one short story and then loads OpenAI's weights.",
       see=("pretraining",), where="05 §3"),

    # ------------------------------------------------------------------ Chapter 6
    _c("classification_finetuning", "6", "Classification fine-tuning", "Training a pretrained LLM to output one of a fixed set of labels.",
       "Here: spam or not spam. Cheaper and more specialized than instruction fine-tuning; the model can only "
       "answer with the classes it was trained on.", see=("instruction_finetuning", "classification_head"),
       where="06 §1"),
    _c("sms_spam", "6", "SMS Spam Collection", "The chapter 6 dataset: 4,825 'ham' and 747 'spam' text messages.",
       "Balanced by keeping 747 random ham messages (undersampling): 1,494 total, split 70/10/20 into 1,045 / "
       "149 / 300.", aka=("spam",), see=("undersampling",), where="06 §2"),
    _c("undersampling", "6", "Undersampling", "Balancing classes by dropping examples of the majority class.",
       "Simple and fast, at the cost of discarding data. The alternative is oversampling or class weights.",
       see=("sms_spam",), where="06 §2"),
    _c("padding", "6", "Padding", "Making sequences the same length by appending a pad token.",
       "Chapter 6 pads every message to the longest training message (120 tokens) with <|endoftext|> (50256). "
       "Chapter 7 pads each batch only to its own longest sequence.", aka=("pad token",),
       see=("special_tokens", "collate"), where="06 §3"),
    _c("classification_head", "6", "Classification head", "Replace the 50,257-way output layer with a 2-way one.",
       "model.out_head = nn.Linear(768, 2): two logits, 'not spam' (0) and 'spam' (1). It is new and random, so "
       "it must be trained.", aka=("out_head",), see=("freezing",), where="06 §5"),
    _c("freezing", "6", "Freezing layers", "Setting requires_grad = False so the optimizer leaves those weights alone.",
       "Chapter 6 freezes everything, then unfreezes the last transformer block, the final norm and the new head. "
       "Fewer trainable weights: faster training and less forgetting.", aka=("requires_grad",),
       see=("classification_head", "lora"), where="06 §5"),
    _c("last_token", "6", "Using the last token's output", "Classify from the last position, the only one that has seen every token.",
       "With causal attention, position i only sees tokens up to i. So the last position's vector summarizes "
       "the whole message: logits = model(x)[:, -1, :].", "Using the first token instead drops test accuracy to "
       "75% (exercise 6.3).", see=("causal_attention",), where="06 §5"),
    _c("accuracy", "6", "Classification accuracy", "The fraction of examples whose argmax label is correct.",
       "Accuracy is easy to read but cannot be optimized directly (not differentiable), so training minimizes "
       "cross-entropy and reports accuracy.", see=("cross_entropy",), where="06 §6"),
    _c("ch6_results", "6", "Chapter 6 results", "97.21% train, 97.32% validation, 95.67% test accuracy after 5 epochs.",
       "Before training: about 45–49% (a random head on balanced classes). The book's run took 5.65 minutes. "
       "lr 5e-5, weight_decay 0.1, batch size 8.", see=("classification_finetuning",),
       where="06 §8"),
    _c("classify_review", "6", "classify_review", "Inference helper: tokenize, truncate/pad, run the model, argmax.",
       "Returns 'spam' or 'not spam' for new text. (The printed book uses pos_emb.weight.shape[1] for the "
       "context length; shape[0] is correct.)", see=("padding",), where="06 §9"),

    # ------------------------------------------------------------------ Chapter 7
    _c("instruction_finetuning", "7", "Instruction fine-tuning", "Supervised training on instruction–response pairs so the model follows instructions.",
       "Turns a text-completing base model into an assistant. Also called supervised fine-tuning (SFT).",
       aka=("SFT", "supervised fine-tuning"), see=("prompt_format", "classification_finetuning"), where="07 §1"),
    _c("instruction_data", "7", "The instruction dataset", "1,100 entries with 'instruction', 'input' (may be empty) and 'output'.",
       "Split 85/10/5 into 935 training, 55 validation and 110 test examples.", see=("prompt_format",),
       where="07 §1"),
    _c("prompt_format", "7", "Prompt formats (Alpaca, Phi-3)", "A fixed template that frames each example.",
       "Alpaca: 'Below is an instruction that describes a task…' then '### Instruction:', optional '### Input:', "
       "'### Response:'. Phi-3: '<|user|>' … '<|assistant|>'. The book uses Alpaca; Phi-3 is shorter.",
       aka=("Alpaca", "Phi-3", "template"), see=("instruction_finetuning",), where="07 §1"),
    _c("collate", "7", "Custom collate function", "Builds each batch: pad, shift targets, mask padding, move to device.",
       "Pad to the longest sequence in this batch with 50256; targets = inputs shifted by one; replace every "
       "padding token in the targets except the first with −100; optionally truncate to allowed_max_length.",
       aka=("custom_collate_fn", "collate_fn"), see=("ignore_index", "padding"), where="07 §2"),
    _c("ignore_index", "7", "ignore_index = −100", "Targets equal to −100 are skipped by PyTorch's cross_entropy.",
       "Used to keep padding out of the loss. The first <|endoftext|> stays a real target so the model learns "
       "when to stop.", see=("collate", "mask_instructions"), where="07 §2"),
    _c("mask_instructions", "7", "Masking the instruction", "Also replacing the prompt's target tokens with −100.",
       "Then the loss covers only the response. The book's exercise 7.2 finds it performs slightly worse here "
       "(about 4 points); results vary by dataset.", see=("ignore_index",), where="07 §2"),
    _c("ch7_model", "7", "Model choice in chapter 7", "The book fine-tunes GPT-2 medium (355M); 124M is too weak to follow instructions well.",
       "Training: 2 epochs, AdamW lr 5e-5, weight_decay 0.1, batch size 8. This repo defaults to 124M "
       "(LLMFS_CH7_MODEL selects medium).", see=("gpt2_sizes",), where="07 §4"),
    _c("llm_judge", "7", "LLM-as-a-judge", "Using a stronger LLM to score the fine-tuned model's answers.",
       "The book asks Llama 3 8B (run locally with Ollama) to score each of the 110 test answers from 0 to 100; "
       "the average is 50.32. Cheap and automatic, but the judge has its own biases.",
       aka=("judge", "evaluation", "Llama 3"), see=("ollama",), where="07 §7"),
    _c("ollama", "7", "Ollama", "A program that runs open-weight LLMs on your own computer behind a local HTTP API.",
       "The book queries http://localhost:11434/api/chat with model 'llama3'. Needed only for chapter 7's "
       "scoring step.", see=("llm_judge",), where="07 §7"),
    _c("preference_tuning", "7", "Preference fine-tuning", "A further stage that trains on which of two answers humans prefer.",
       "RLHF (InstructGPT) or DPO. Makes answers more helpful and better aligned. Not covered in the book's code; "
       "the natural next step.", aka=("RLHF", "DPO"), see=("instruction_finetuning",), where="07 §8"),

    # ------------------------------------------------------------------ Appendix D
    _c("warmup", "D", "Learning-rate warmup", "Increase the learning rate linearly from a small value to its peak over the first steps.",
       "Early gradients from random weights are large and noisy; small early steps avoid destabilizing updates. "
       "Typical warmup: 0.1–20% of all steps (appendix D: 20%, 27 steps).", aka=("warm-up",),
       see=("cosine_decay",), where="08 §1"),
    _c("cosine_decay", "D", "Cosine decay", "After warmup, lower the learning rate along a half cosine to a minimum.",
       "lr = min_lr + (peak − min_lr) · ½ (1 + cos(π · progress)). Slows the steps down as training approaches "
       "a minimum.", aka=("cosine annealing", "schedule"), see=("warmup",), where="08 §2"),
    _c("grad_clipping", "D", "Gradient clipping", "If the total gradient norm exceeds max_norm, scale all gradients down to max_norm.",
       "torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) after backward() and before step(). The "
       "direction is kept; only the length shrinks.", aka=("clip_grad_norm_", "max_norm"), see=("l2_norm",),
       where="08 §3"),
    _c("l2_norm", "D", "L2 norm", "The length of a vector: square root of the sum of squares.",
       "For gradient clipping, all gradients of all parameters count as one long vector. The book's example "
       "[[1, 2], [2, 4]] has norm 5; clipping to 1 multiplies it by 1/5.", aka=("Euclidean norm",),
       see=("grad_clipping",), where="08 §3"),
    _c("train_model", "D", "train_model (appendix D)", "train_model_simple plus warmup, cosine decay and gradient clipping.",
       "Sets the learning rate in optimizer.param_groups at every step. The peak is read from the optimizer's lr "
       "(the book's unused peak_lr = 5e-4 means AdamW's default 0.001 is the real peak).",
       see=("warmup", "cosine_decay", "grad_clipping"), where="08 §4"),

    # ------------------------------------------------------------------ Appendix E
    _c("lora", "E", "LoRA (low-rank adaptation)", "Fine-tune by learning a small low-rank update A·B while the original weights stay frozen.",
       "For a 768 × 768 weight, r = 16 means A (768 × 16) and B (16 × 768): 24,576 trainable numbers instead of "
       "589,824. Output = x W + α · x A B.", "The most widely used parameter-efficient fine-tuning method.",
       aka=("low-rank adaptation", "PEFT", "adapter"), see=("lora_rank", "lora_init", "lora_merge"), where="09 §3"),
    _c("lora_rank", "E", "LoRA rank r", "The inner dimension of A and B; it caps the rank of the update.",
       "Small r = fewer parameters but less expressive updates. The book uses r = 16 and α = 16. Trainable "
       "parameters grow linearly with r.", see=("lora", "lora_alpha"), where="09 §3"),
    _c("lora_alpha", "E", "LoRA alpha", "A scaling factor for the LoRA update.",
       "The book multiplies the update by α. The LoRA paper and Hugging Face PEFT multiply by α / r, so the same "
       "numbers mean different update sizes in the two conventions.", see=("lora_rank",), where="09 §5"),
    _c("lora_init", "E", "LoRA initialization", "A random (Kaiming), B zeros: the update A·B starts at exactly zero.",
       "So the wrapped model starts identical to the pretrained one: same accuracy before training (46.25% / "
       "45.00% / 48.75% on the spam task).", see=("lora",), where="09 §3"),
    _c("lora_counts", "E", "LoRA parameter counts (spam task)", "124,441,346 before; 0 after freezing; 2,666,528 with LoRA.",
       "Per block: 4 attention matrices × 24,576 + 2 feed-forward matrices × 61,440 = 221,184; × 12 = 2,654,208; "
       "plus 12,320 for the head's LoRA path.", see=("lora",), where="09 §3"),
    _c("lora_merge", "E", "Merging LoRA weights", "After training, fold the update into the weight: W' = W + α (A B)ᵀ.",
       "The merged layer is an ordinary Linear layer, so inference costs nothing extra. Keep A and B separate "
       "instead to swap task adapters on one base model.", see=("lora",), where="09 §5"),
    _c("lora_results", "E", "Appendix E results", "100.00% train, 96.64% validation, 98.00% test accuracy.",
       "Better than chapter 6's last-block fine-tuning (95.67% test) with 2.1% of the parameters trainable, but "
       "slower in the book's runs (12.10 minutes vs 5.65) because gradients flow through all 12 blocks.",
       see=("ch6_results",), where="09 §4"),

    # ------------------------------------------------------------------ Beyond the book
    _c("kv_cache", "X", "KV cache", "Store the keys and values of earlier tokens during generation instead of recomputing them.",
       "Each new token then needs attention only for itself against the cached keys and values. Big speed-up for "
       "long generations, at the cost of memory that grows with the sequence length.",
       see=("gqa", "autoregressive"), where=""),
    _c("rope", "X", "RoPE (rotary positional embeddings)", "Encode positions by rotating query and key vectors by position-dependent angles.",
       "Attention scores then depend on the relative distance between tokens. Used by Llama, Qwen, Gemma and "
       "most current open models instead of GPT-2's learned absolute embeddings.", aka=("rotary",),
       see=("positional_embedding",), where=""),
    _c("rmsnorm", "X", "RMSNorm", "Layer norm without mean subtraction or shift: divide by the root mean square, then scale.",
       "Slightly cheaper, works as well in practice; the default in Llama-style models.",
       see=("layer_norm",), where=""),
    _c("swiglu", "X", "SwiGLU", "A gated feed-forward network: (SiLU(x W₁) ⊙ x W₃) W₂.",
       "Replaces GELU's single path with a gated one; most modern LLMs use it.", aka=("SiLU", "gated"),
       see=("feed_forward", "gelu"), where=""),
    _c("gqa", "X", "Grouped-query attention (GQA)", "Several query heads share one key/value head.",
       "Cuts the size of the KV cache (and memory traffic) with little loss in quality. Used in Llama 2 70B, "
       "Llama 3 and many others.", see=("multi_head", "kv_cache"), where=""),
    _c("moe", "X", "Mixture of experts (MoE)", "Many feed-forward 'experts' per block; a router sends each token to a few.",
       "Total parameters grow a lot while compute per token stays modest (only the chosen experts run). Used in "
       "DeepSeek V3, Qwen3 MoE and Llama 4.", see=("feed_forward",), where=""),
    _c("flash_attention", "X", "FlashAttention", "Exact attention computed in tiles so the n × n matrix never sits in slow GPU memory.",
       "Same result as the book's MultiHeadAttention, much faster for long sequences. PyTorch's "
       "scaled_dot_product_attention can use it.", see=("scaled_dot_product",), where="03 §5"),
    _c("reasoning_models", "X", "Reasoning models", "LLMs trained to write out intermediate reasoning before the final answer.",
       "Often trained with reinforcement learning on verifiable rewards (math, code). The subject of Raschka's "
       "follow-up book, Build a Reasoning Model (From Scratch).", see=("preference_tuning",), where=""),
]

# --------------------------------------------------------------------------------------------- cards
# (chapter, kind, question, answer). kinds: recall, number, why, predict, bug, order
CARDS = [
    # Appendix A
    ("A", "recall", "Name the three parts of PyTorch the book relies on.",
     "A tensor library (NumPy-like, GPU-capable), autograd (automatic gradients) and a deep-learning library (torch.nn, losses, optimizers)."),
    ("A", "recall", "What is the rank of a tensor of shape (2, 6, 768)?", "3 (three dimensions: here batch, tokens, features)."),
    ("A", "recall", "Default dtype of torch.tensor([1, 2, 3]) and of torch.tensor([1.0, 2.0])?", "int64 and float32."),
    ("A", "why", "When does .view fail where .reshape works?", "When the tensor is not contiguous in memory (for example after .transpose); .reshape copies if it must."),
    ("A", "recall", "What does loss.backward() do?", "Walks the computation graph backwards and stores ∂loss/∂p in p.grad for every parameter p that requires gradients."),
    ("A", "order", "Put the four lines of a training step in order: optimizer.step(), loss = ..., optimizer.zero_grad(), loss.backward()",
     "optimizer.zero_grad() → loss = ... → loss.backward() → optimizer.step()."),
    ("A", "why", "Why call optimizer.zero_grad() every step?", "PyTorch adds new gradients to the old ones in .grad. Without resetting, each update would use the sum of all previous gradients."),
    ("A", "recall", "model.eval() vs torch.no_grad(): what does each do?", "eval() changes layer behavior (dropout off). no_grad() stops recording the computation graph (saves memory and time). Use both for evaluation."),
    ("A", "number", "How many parameters does appendix A's network (50 inputs → 30 → 20 → 3 outputs) have?", "2,213 = (50·30 + 30) + (30·20 + 20) + (20·3 + 3)."),
    ("A", "recall", "What does a Dataset's __getitem__ return, and what does the DataLoader add?", "One example (features, label). The DataLoader groups examples into batches, shuffles them and can load in parallel."),
    ("A", "why", "Why drop_last=True for the training loader?", "A very small last batch gives a noisy gradient update; dropping it keeps updates consistent."),
    ("A", "recall", "How do you save and restore a model's weights?", "torch.save(model.state_dict(), 'm.pth') and model.load_state_dict(torch.load('m.pth'))."),
    ("A", "bug", "RuntimeError: expected all tensors to be on the same device. Most likely cause?", "The model was moved to the GPU but a batch was not (or the reverse). Call .to(device) on both."),
    ("A", "recall", "What does DistributedDataParallel do?", "Runs a model copy on each GPU, gives each a different data slice, and averages gradients after each backward pass."),
    ("A", "number", "How many parameters does a Linear(30, 20) layer have?", "30 × 20 weights + 20 biases = 620."),

    # Chapter 1
    ("1", "recall", "What single task is a GPT trained on during pretraining?", "Predicting the next token given all previous tokens."),
    ("1", "why", "Why is pretraining called self-supervised?", "The labels come from the text itself: each token's target is just the next token, so no human annotation is needed."),
    ("1", "recall", "BERT vs GPT: which half of the transformer, and what does each predict?", "BERT: encoder only, predicts masked words. GPT: decoder only, predicts the next word."),
    ("1", "recall", "What was the original 2017 transformer designed for?", "Machine translation, with an encoder reading the source sentence and a decoder writing the translation."),
    ("1", "recall", "What are the two training stages behind a ChatGPT-like model in this book?", "Pretraining on unlabeled text (base model), then fine-tuning on labeled data (classification or instructions)."),
    ("1", "number", "How many tokens was GPT-3 trained on, out of how many available?", "300 billion, sampled from a 499-billion-token dataset."),
    ("1", "number", "GPT-3: how many parameters and transformer layers?", "175 billion parameters, 96 layers."),
    ("1", "number", "Estimated cost of GPT-3's pretraining according to the book?", "About $4.6 million of cloud compute."),
    ("1", "recall", "Name the book's three stages.", "1: build (data, attention, architecture). 2: pretrain (training loop, evaluation, loading weights). 3: fine-tune (classifier, assistant)."),
    ("1", "recall", "What is emergent behavior?", "An ability the model was never trained for directly, such as translation, that appears from next-word prediction on diverse text."),
    ("1", "recall", "Zero-shot vs few-shot prompting?", "Zero-shot: task description only. Few-shot: a few solved examples are included in the prompt."),
    ("1", "why", "Why can next-word prediction teach a model so much?", "To predict well across varied text, the model has to capture grammar, facts and patterns of reasoning that the text contains."),
    ("1", "why", "Why does a bigram model generate poor text even with perfect counts?", "It sees only one previous token, so it cannot use any longer context."),
    ("1", "number", "Which data source dominated GPT-3's mix?", "Filtered CommonCrawl web data: 410 billion tokens, 60% of the training mix."),

    # Chapter 2
    ("2", "why", "Why must tokens be turned into embeddings?", "Networks compute with continuous numbers; embeddings map each discrete token ID to a trainable vector."),
    ("2", "number", "How many characters and GPT-2 tokens does The Verdict have?", "20,479 characters; 5,145 GPT-2 tokens."),
    ("2", "number", "Size of chapter 2's simple vocabulary for The Verdict (before special tokens)?", "1,130 unique tokens."),
    ("2", "number", "IDs of <|endoftext|> and <|unk|> in chapter 2's vocabulary?", "1130 and 1131."),
    ("2", "number", "GPT-2's vocabulary size, and the ID of <|endoftext|>?", "50,257; ID 50256 (the last one)."),
    ("2", "recall", "How does BPE cope with a word it has never seen?", "It splits it into known subwords, down to single bytes if needed, so it never needs an <|unk|> token."),
    ("2", "recall", "Describe one step of BPE training.", "Count all adjacent token pairs, merge the most frequent pair into a new token, add it to the vocabulary, and repeat."),
    ("2", "recall", "In the sliding-window dataset, how is the target related to the input?", "It is the same window shifted one token to the right: target[i] is the token after input[i]."),
    ("2", "predict", "max_length = 4 and stride = 4: do the windows overlap? And with stride = 1?", "No overlap with stride 4 (each token used once). With stride 1 consecutive windows share 3 tokens."),
    ("2", "recall", "What does nn.Embedding(50257, 256) contain?", "A trainable 50,257 × 256 matrix; row i is token i's 256-dimensional vector."),
    ("2", "why", "Why is an embedding lookup the same as a one-hot matrix multiplication?", "Multiplying a one-hot vector by the weight matrix selects exactly one row; the lookup selects that row directly."),
    ("2", "why", "Why does a GPT need positional embeddings?", "Self-attention ignores order on its own; without position information 'dog bites man' and 'man bites dog' look alike."),
    ("2", "number", "Shape of the input embeddings for batch 8, 4 tokens, embedding size 256?", "(8, 4, 256): token embeddings (8, 4, 256) plus positional embeddings (4, 256), broadcast over the batch."),
    ("2", "recall", "What kind of positional embeddings does GPT-2 use?", "Learned absolute positional embeddings: one trainable vector per position, up to 1,024."),
    ("2", "bug", "SimpleTokenizerV1 raises KeyError: 'Hello'. Why, and what are the two fixes?", "'Hello' is not in the vocabulary built from The Verdict. Fix: map unknown words to <|unk|> (V2) or use BPE."),
    ("2", "recall", "Which special tokens does GPT-2 use?", "Only <|endoftext|>. It also serves as the padding token; there is no [UNK], [BOS] or [PAD]."),
    ("2", "why", "Why keep punctuation as separate tokens?", "Punctuation carries meaning, and splitting it off keeps 'step' and 'step.' from becoming different vocabulary entries."),
    ("2", "number", "Embedding size of GPT-2 small vs GPT-3?", "768 vs 12,288."),
    ("2", "recall", "What is the role of stride when creating training examples?", "It is how far the window moves between examples; smaller stride gives more but more overlapping (correlated) examples."),

    # Chapter 3
    ("3", "order", "The three steps of simple self-attention for one query?", "1) scores: dot product of the query with every input; 2) weights: softmax over the scores; 3) context vector: weighted sum of the inputs."),
    ("3", "number", "Context vector of 'journey' in the book's example (no trainable weights)?", "[0.4419, 0.6515, 0.5683]."),
    ("3", "why", "Why softmax rather than dividing the scores by their sum?", "Softmax keeps weights positive even for negative scores, handles extreme values well and gives better gradients."),
    ("3", "recall", "What are the roles of query, key and value?", "Query: what this token looks for. Key: what each token offers for matching. Value: the content that gets mixed into the output."),
    ("3", "why", "Why divide attention scores by √d_k?", "Dot products grow with the dimension; large scores make softmax nearly one-hot, where gradients vanish. Scaling keeps their spread near 1."),
    ("3", "number", "What is d_k for one head of GPT-2 small?", "64 (768 / 12 heads)."),
    ("3", "recall", "Difference between SelfAttention_v1 and v2?", "v2 uses nn.Linear layers instead of nn.Parameter matrices: same math, better initialization, optional bias."),
    ("3", "why", "What does the causal mask prevent?", "Tokens attending to later tokens, which would let the model see the token it is supposed to predict."),
    ("3", "recall", "Two ways to apply the causal mask?", "Softmax, zero the upper triangle, renormalize rows; or set future scores to −∞, then softmax (simpler, same result)."),
    ("3", "why", "Why does filling with −∞ before softmax work?", "e^(−∞) = 0, so masked positions get zero weight and the other weights still sum to 1."),
    ("3", "bug", "You zero the future attention weights after softmax but forget to renormalize. Symptom?", "Rows no longer sum to 1 (earlier tokens get smaller totals), unlike the book's output."),
    ("3", "number", "Dropout with p = 0.5 keeps an attention weight of 0.2. What is its new value?", "0.4: kept values are scaled by 1 / (1 − 0.5) = 2."),
    ("3", "recall", "Is dropout active during generation?", "No. model.eval() switches dropout off."),
    ("3", "why", "Why store the causal mask with register_buffer?", "It is not trainable but must move with the model to the GPU and be saved in the state_dict."),
    ("3", "recall", "Multi-head attention in one sentence?", "Several attention heads with separate projections run in parallel; their outputs are concatenated and mixed by out_proj."),
    ("3", "number", "Output shape of MultiHeadAttentionWrapper with 2 heads of d_out = 2 on a (2, 6, 3) batch?", "(2, 6, 4): the two 2-dimensional head outputs are concatenated."),
    ("3", "why", "Why is MultiHeadAttention faster than the wrapper?", "It computes all heads with one large matrix multiplication instead of looping over separate head modules."),
    ("3", "number", "What does .view(b, n, heads, head_dim).transpose(1, 2) turn (2, 6, 768) into for 12 heads?", "(2, 12, 6, 64)."),
    ("3", "number", "Shape of the attention-score tensor inside multi-head attention?", "(batch, heads, tokens, tokens)."),
    ("3", "predict", "If every key vector were identical, what would the attention weights look like?", "Uniform: every token gets weight 1/n, so the context vector is the plain average of the values."),
    ("3", "recall", "What problem did Bahdanau attention (2014) solve?", "It let an RNN decoder look at all encoder states instead of one compressed hidden state."),
    ("3", "recall", "What is 'self' about self-attention?", "Queries, keys and values all come from the same sequence."),
    ("3", "predict", "Causal mask on 6 tokens: how many attention weights are nonzero (before dropout)?", "21 = 6 + 5 + 4 + 3 + 2 + 1 (the lower triangle including the diagonal)."),
    ("3", "recall", "What does out_proj do in MultiHeadAttention?", "A Linear layer that mixes the concatenated head outputs back into one d_out-dimensional vector."),

    # Chapter 4
    ("4", "recall", "List GPT_CONFIG_124M.", "vocab_size 50257, context_length 1024, emb_dim 768, n_heads 12, n_layers 12, drop_rate 0.1, qkv_bias False."),
    ("4", "recall", "What does layer normalization do to each token's vector?", "Subtracts its mean and divides by its standard deviation (over the 768 features), then applies a trainable scale and shift."),
    ("4", "why", "Why layer norm instead of batch norm in LLMs?", "It normalizes each example independently, so it works the same for any batch size, including 1 at inference and across GPUs."),
    ("4", "why", "Why does the book's LayerNorm use unbiased=False?", "Dividing by n (not n − 1) matches GPT-2's original implementation; for 768 features the difference is negligible."),
    ("4", "recall", "GELU vs ReLU?", "GELU is smooth and lets small negative values through, so negative inputs still get gradients; ReLU outputs 0 for all negatives."),
    ("4", "number", "Hidden size of GPT-2 small's feed-forward network?", "3,072 = 4 × 768."),
    ("4", "number", "Parameters in one feed-forward block of GPT-2 small?", "4,722,432 = (768·3072 + 3072) + (3072·768 + 768)."),
    ("4", "number", "Parameters in one multi-head attention module of GPT-2 small (qkv_bias False)?", "2,360,064 = 3 · 768² + (768² + 768)."),
    ("4", "why", "What problem do shortcut connections solve?", "Vanishing gradients: adding the input to the output gives gradients a direct path back to early layers."),
    ("4", "number", "In the book's shortcut demo, the first layer's mean gradient with vs without shortcuts?", "About 0.2217 with shortcuts vs 0.0002 without."),
    ("4", "order", "Write the transformer block's forward pass.", "x = x + drop(att(norm1(x))); then x = x + drop(ff(norm2(x)))."),
    ("4", "why", "Why can transformer blocks be stacked any number of times?", "Each block maps (batch, tokens, 768) to the same shape."),
    ("4", "order", "Put in order: out_head, trf_blocks, tok_emb + pos_emb, final_norm, drop_emb.", "tok_emb + pos_emb → drop_emb → trf_blocks → final_norm → out_head."),
    ("4", "number", "Output shape of GPTModel for an input of shape (2, 4)?", "(2, 4, 50257): a logit for every vocabulary token at every position."),
    ("4", "number", "Total parameters of the book's GPTModel (124M config)?", "163,009,536."),
    ("4", "why", "Why is GPT-2 small called 124M when the book counts 163M?", "Weight tying: GPT-2 reuses the token embedding matrix as the output layer. 163,009,536 − 38,597,376 = 124,412,160."),
    ("4", "number", "Memory needed for 163M float32 parameters?", "About 621.83 MB (4 bytes each)."),
    ("4", "order", "What does generate_text_simple do in each step?", "Crop to the context size, run the model, take the last position's logits, argmax, append the new token."),
    ("4", "why", "Why does greedy generation not need softmax?", "Softmax preserves order: the largest logit is also the largest probability."),
    ("4", "why", "Why crop the input to context_size before each forward pass?", "The positional embedding table has only context_length rows, so longer sequences cannot be embedded."),
    ("4", "predict", "What does an untrained GPTModel produce from 'Hello, I am'?", "Gibberish, for example 'Featureiman Byeswickattribute argue': the weights are random."),
    ("4", "number", "GPT-2 medium, large and XL: emb_dim / layers / heads?", "medium 1024/24/16, large 1280/36/20, XL 1600/48/25."),
    ("4", "recall", "Pre-LN vs post-LN?", "Pre-LN (GPT-2) normalizes before attention and feed-forward inside the residual branch; the original transformer normalized after the addition. Pre-LN trains more stably."),
    ("4", "number", "How many parameters does one LayerNorm with emb_dim 768 have?", "1,536 (768 scale + 768 shift)."),
    ("4", "bug", "Your LayerNorm forgets keepdim=True in mean(dim=-1). What happens?", "The mean has shape (b, n) instead of (b, n, 1), so x − mean broadcasts wrongly or raises a shape error."),

    # Chapter 5
    ("5", "order", "Compute the loss by hand from logits: list the steps.", "softmax → probability of each target token → log → average → negate."),
    ("5", "why", "Why minimize the negative log probability instead of maximizing probability?", "Logs turn tiny products into manageable sums, and minimizing a negative is the standard optimizer convention."),
    ("5", "recall", "How do you call cross_entropy for logits (b, n, V) and targets (b, n)?", "F.cross_entropy(logits.flatten(0, 1), targets.flatten()): shapes (b·n, V) and (b·n)."),
    ("5", "recall", "What is perplexity?", "exp(loss): roughly the number of tokens the model is choosing between. Untrained: close to the vocabulary size."),
    ("5", "number", "Loss of the untrained model on The Verdict, and the uniform-guess value?", "About 10.99 (train 10.988, validation 10.981); a uniform guess gives ln(50,257) ≈ 10.82."),
    ("5", "number", "The book's example loss 10.7940 corresponds to what perplexity?", "About 48,726 (e^10.794)."),
    ("5", "number", "How many training and validation batches does The Verdict give in chapter 5?", "9 training batches and 1 validation batch (batch size 2, 256-token windows, 90/10 split)."),
    ("5", "recall", "Chapter 5's optimizer settings?", "AdamW, lr 0.0004, weight_decay 0.1, 10 epochs."),
    ("5", "recall", "Signs of overfitting in chapter 5?", "Training loss falls below 1 while validation loss stays around 6.5, and generated text repeats passages from the story."),
    ("5", "recall", "What does temperature do?", "Divides logits by T before softmax. T < 1 sharpens (more deterministic), T > 1 flattens (more random)."),
    ("5", "predict", "What happens as the temperature approaches 0?", "Sampling approaches greedy (argmax) decoding."),
    ("5", "recall", "What does top-k sampling do?", "Keeps the k largest logits, sets the rest to −∞, then samples among the survivors."),
    ("5", "predict", "Top-k with k = 1?", "Equivalent to greedy decoding, whatever the temperature."),
    ("5", "order", "Order of operations in the book's generate()?", "Crop context → last-position logits → top-k filter → temperature scaling → softmax → sample (argmax if T = 0) → append; stop at eos_id."),
    ("5", "number", "In the book's 1,000-sample experiment at T = 1, how often does 'forward' appear?", "582 times ('toward' 343, 'closer' 73, 'pizza' 0)."),
    ("5", "why", "Why save the optimizer's state_dict with the model?", "AdamW keeps running averages per parameter; resuming without them resets its adaptive step sizes."),
    ("5", "recall", "Which config changes does loading OpenAI's GPT-2 require?", "context_length 1024 and qkv_bias True (plus the size's emb_dim, n_layers, n_heads)."),
    ("5", "recall", "How is OpenAI's c_attn weight mapped onto W_query, W_key and W_value?", "Split the (768, 2304) matrix into three (768, 768) parts and transpose each (OpenAI's Conv1D stores in × out)."),
    ("5", "number", "Pretraining cost example given in the book?", "Llama 2 7B: 184,320 A100 GPU hours on 2 trillion tokens, about $690,000."),
    ("5", "bug", "Top-k filtering with top_logits[:, -1] works for one prompt but fails for a batch of prompts. Why?", "top_logits[:, -1] has shape (b,), which cannot broadcast against logits (b, V). Use top_logits[:, -1:] to keep shape (b, 1)."),
    ("5", "bug", "Validation loss is much lower than expected and generations are identical every run. What did you forget?", "Probably model.eval() for dropout (and seeds), or you are evaluating on training data. Check eval mode and the split."),
    ("5", "why", "Why pretrain on a 20,000-character story at all?", "To run the exact pretraining code in minutes on a laptop; real pretraining differs only in data size and compute."),
    ("5", "recall", "Real GPT-2's most likely next token after 'Every effort moves you'?", "' forward' (about 17% probability for GPT-2 small)."),

    # Chapter 6
    ("6", "recall", "Classification vs instruction fine-tuning?", "Classification: output one of fixed labels (spam / not spam). Instruction: generate free-text responses to instructions."),
    ("6", "number", "Spam dataset: class counts before and after balancing?", "4,825 ham and 747 spam; undersampled to 747 + 747 = 1,494."),
    ("6", "number", "Chapter 6 split sizes?", "1,045 train / 149 validation / 300 test (70/10/20)."),
    ("6", "number", "Longest training message in tokens, and the padding token?", "120 tokens; padded with <|endoftext|> (50256)."),
    ("6", "recall", "How is GPT-2 turned into a classifier?", "Replace out_head with nn.Linear(768, 2), freeze the model, unfreeze the last transformer block, the final norm and the new head."),
    ("6", "why", "Why classify from the last token's output?", "With causal attention only the last position has seen the whole message."),
    ("6", "number", "Test accuracy if you use the first token instead of the last (exercise 6.3)?", "75.00%, down from 95.67%."),
    ("6", "number", "Chapter 6 accuracies before and after fine-tuning?", "Before: about 45–49% (random head). After 5 epochs: 97.21% train, 97.32% validation, 95.67% test."),
    ("6", "recall", "Chapter 6 training settings?", "AdamW lr 5e-5, weight_decay 0.1, batch size 8, 5 epochs, eval every 50 steps on 5 batches."),
    ("6", "why", "Why train on cross-entropy but report accuracy?", "Accuracy is not differentiable (argmax), so it cannot drive gradients; cross-entropy is its smooth stand-in."),
    ("6", "number", "Exercise 6.2: test accuracy when fine-tuning the whole model?", "96.67% (vs 95.67% with only the last block)."),
    ("6", "number", "Exercise 6.1: test accuracy when padding everything to 1,024 tokens?", "78.33%: far worse, the last position is mostly padding."),
    ("6", "why", "Why freeze most layers?", "Faster training, less memory, and less risk of overwriting what pretraining learned; the lower layers capture general language features."),
    ("6", "bug", "The printed classify_review reads the supported context length from pos_emb.weight.shape[1]. What is wrong, and when does it matter?",
     "shape[1] is the embedding size (768); the context length is shape[0] (1,024). It matters once max_length exceeds 768: inputs get cut to 768 tokens."),
    ("6", "recall", "What are the two labels and their IDs?", "0 = not spam (ham), 1 = spam."),

    # Chapter 7
    ("7", "recall", "What is instruction fine-tuning?", "Supervised training on instruction–response pairs so that a base model learns to follow instructions (SFT)."),
    ("7", "number", "Size and split of the chapter 7 dataset?", "1,100 entries: 935 train, 55 validation, 110 test (85/10/5)."),
    ("7", "recall", "The three fields of each instruction example?", "'instruction', 'input' (may be empty) and 'output'."),
    ("7", "recall", "Section headers of the Alpaca prompt format?", "A fixed preamble, then '### Instruction:', optional '### Input:', and '### Response:'."),
    ("7", "recall", "How does the Phi-3 format differ from Alpaca?", "It wraps the prompt in '<|user|>' and the answer after '<|assistant|>': shorter, with no preamble."),
    ("7", "order", "What does custom_collate_fn do, in order?", "Pad each sequence to the batch's longest (+1) with 50256 → inputs = all but last → targets = shifted by one → replace all padding in targets except the first with −100 → optionally truncate → move to device."),
    ("7", "why", "Why pad per batch instead of to the longest example in the dataset?", "Less padding per batch, so less wasted computation."),
    ("7", "recall", "What does ignore_index = −100 mean?", "PyTorch's cross_entropy skips targets equal to −100, so padding does not count toward the loss."),
    ("7", "why", "Why keep the first <|endoftext|> in the targets?", "So the model learns to produce an end token and stop after its answer."),
    ("7", "number", "Exercise 7.2: what happens when the instruction tokens are masked too?", "Performance gets slightly worse in the book's run (about 4 points lower score)."),
    ("7", "recall", "Which GPT-2 size does the book fine-tune in chapter 7, and why not 124M?", "GPT-2 medium (355M); 124M is too small to follow instructions convincingly."),
    ("7", "recall", "Chapter 7 training settings?", "2 epochs, AdamW lr 5e-5, weight_decay 0.1, batch size 8, allowed_max_length 1024."),
    ("7", "recall", "How does the book score the fine-tuned model's answers?", "LLM-as-a-judge: Llama 3 8B (via Ollama) scores each answer from 0 to 100 against the reference answer."),
    ("7", "number", "Average judge score of the book's fine-tuned GPT-2 medium?", "50.32 (over all 110 test answers)."),
    ("7", "recall", "How is the response extracted from the generated text?", "Drop the input prompt (the first len(prompt) characters), remove '### Response:' and strip whitespace."),
    ("7", "why", "Weakness of LLM-as-a-judge?", "The judge has its own biases and errors (length, style, self-preference); scores are noisy and not human-validated."),
    ("7", "recall", "What usually comes after instruction fine-tuning?", "Preference tuning (RLHF or DPO) to make answers more helpful and better aligned."),
    ("7", "number", "Exercise 7.4: how does LoRA change instruction fine-tuning?", "About 28% faster training with a similar score (about 50)."),
    ("7", "bug", "The model rambles past its answer and never stops. Which collate detail might be missing?", "Keeping one <|endoftext|> as a real target: if all end tokens are masked, the model never learns to stop."),

    # Appendix D
    ("D", "why", "Why warm up the learning rate?", "Random weights give large, noisy gradients; small early steps avoid destabilizing updates."),
    ("D", "number", "Appendix D's warmup: total steps, warmup steps, initial and peak learning rates?", "135 total steps (9 batches × 15 epochs), 27 warmup steps (20%), 0.0001 rising to 0.01."),
    ("D", "recall", "Cosine decay formula after warmup?", "lr = min_lr + (peak − min_lr) · ½ · (1 + cos(π · progress)), progress going 0 → 1."),
    ("D", "predict", "Learning rate halfway through the cosine phase?", "The midpoint between peak and minimum: cos(π/2) = 0 gives ½ · (peak + min)."),
    ("D", "recall", "What does clip_grad_norm_(params, max_norm=1.0) do?", "If the norm of all gradients together exceeds 1, it scales every gradient by 1 / norm; the direction is unchanged."),
    ("D", "number", "L2 norm of the gradient [[1, 2], [2, 4]], and after clipping to 1?", "5; clipped: [[0.2, 0.4], [0.4, 0.8]]."),
    ("D", "number", "Largest gradient before and after clipping in the book's demo?", "0.0411 before, 0.0185 after (the total norm was about 2.2)."),
    ("D", "order", "Where does clipping go in the training step?", "After loss.backward(), before optimizer.step()."),
    ("D", "bug", "In train_model, which learning rate is the peak?", "The optimizer's lr. The book's peak_lr = 5e-4 is never passed to AdamW, so the default 0.001 is used."),
    ("D", "bug", "The printed train_model clips when global_step > warmup_steps. What is off?", "It skips clipping on the first step after warmup; >= clips from that step on (fixed in this repo)."),
    ("D", "recall", "How do you change the learning rate during training in PyTorch?", "Set param_group['lr'] for every group in optimizer.param_groups at each step."),

    # Appendix E
    ("E", "recall", "Core idea of LoRA?", "Freeze W and learn a low-rank update ΔW = A·B (A: d_in × r, B: r × d_out); output = x W + α · x A B."),
    ("E", "number", "LoRA parameters for one 768 × 768 matrix at r = 16?", "24,576 = 16 · (768 + 768), versus 589,824 for the full matrix."),
    ("E", "number", "LoRA parameters for a 768 × 3,072 feed-forward matrix at r = 16?", "61,440 = 16 · (768 + 3,072)."),
    ("E", "number", "Trainable parameters on the spam task: before, after freezing, after LoRA?", "124,441,346 → 0 → 2,666,528."),
    ("E", "why", "Why is B initialized to zeros?", "Then A·B = 0 at the start, so the model starts exactly as the pretrained one (same accuracy before training)."),
    ("E", "why", "Why are the accuracies identical before and after wrapping with LoRA?", "B = 0 makes every LoRA path output zero, so nothing changes until training starts."),
    ("E", "number", "Appendix E's final accuracies?", "100.00% train, 96.64% validation, 98.00% test."),
    ("E", "why", "Why is LoRA training slower per step than chapter 6's approach on a laptop?", "Every block has LoRA parameters, so gradients flow back through all 12 blocks; chapter 6 only trained the last block."),
    ("E", "recall", "How do you remove LoRA's inference overhead?", "Merge: W' = W + α (A B)ᵀ (transposed for nn.Linear's (out, in) layout); then use a plain Linear layer."),
    ("E", "recall", "Book's LoRA scaling vs the LoRA paper / PEFT?", "The book multiplies by α; the paper and PEFT multiply by α / r."),
    ("E", "bug", "You call replace_linear_with_lora first and then freeze all parameters. Result?", "A and B are frozen too: 0 trainable parameters, nothing learns. Freeze first, then replace."),
    ("E", "why", "Practical benefit of LoRA beyond memory?", "One small adapter file per task on top of a single shared base model."),
    ("E", "recall", "Name two LoRA descendants.", "QLoRA (LoRA on a 4-bit quantized base model) and DoRA (weight-decomposed LoRA)."),

    # Beyond the book
    ("X", "recall", "What does a KV cache store, and why?", "The keys and values of all previous tokens, so each new token's attention does not recompute them: faster generation, more memory."),
    ("X", "recall", "What replaced GPT-2's learned positional embeddings in most modern LLMs?", "RoPE: rotary positional embeddings applied to queries and keys inside attention."),
    ("X", "recall", "RMSNorm vs LayerNorm?", "RMSNorm skips the mean subtraction and the shift; it only divides by the root mean square and scales."),
    ("X", "recall", "What is grouped-query attention?", "Several query heads share one key/value head, which shrinks the KV cache."),
    ("X", "recall", "What is a mixture-of-experts layer?", "Many feed-forward experts with a router that sends each token to only a few of them."),
    ("X", "recall", "Which feed-forward variant do most modern LLMs use instead of GELU?", "SwiGLU: a gated feed-forward network with SiLU activation."),
]


def card_id(card) -> str:
    """Stable id from the question text, so edits to answers keep the quiz history."""
    return hashlib.sha1(card[2].encode("utf-8")).hexdigest()[:10]


def concepts_by_id() -> dict:
    return {c["id"]: c for c in CONCEPTS}


def validate() -> list[str]:
    """Consistency checks used by the tests: unique ids, known chapters, valid cross-references."""
    problems, ids = [], set()
    for c in CONCEPTS:
        if c["id"] in ids:
            problems.append(f"duplicate concept id {c['id']}")
        ids.add(c["id"])
        if c["ch"] not in CHAPTERS:
            problems.append(f"{c['id']}: unknown chapter {c['ch']}")
    for c in CONCEPTS:
        for ref in c["see"]:
            if ref not in ids:
                problems.append(f"{c['id']}: unknown reference {ref}")
    kinds = {"recall", "number", "why", "predict", "bug", "order"}
    qids = set()
    for card in CARDS:
        if card[0] not in CHAPTERS or card[1] not in kinds:
            problems.append(f"bad card {card[2][:40]}")
        if card_id(card) in qids:
            problems.append(f"duplicate card {card[2][:40]}")
        qids.add(card_id(card))
    return problems


if __name__ == "__main__":
    print(f"{len(CONCEPTS)} concepts, {len(CARDS)} cards")
    for ch in CHAPTER_ORDER:
        n_c = sum(c["ch"] == ch for c in CONCEPTS)
        n_q = sum(card[0] == ch for card in CARDS)
        print(f"  {ch}: {CHAPTERS[ch][0]:58s} {n_c:3d} concepts {n_q:3d} cards")
    print("problems:", validate() or "none")
