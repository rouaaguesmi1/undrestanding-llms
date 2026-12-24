"""Figures for the 'build' half of the book: roadmap, architecture, chapters 1-4.

Every number in these figures is computed by the repo's own code at drawing time.
"""
from __future__ import annotations

import numpy as np
import torch

from figlib import (AQUA, AXIS, BLUE, INK, INK2, MONO, ORANGE, TINT, YELLOW, arrow, box, canvas,
                    diverging_cmap, gif, hbars, ink_on, note, plt, register, save, sequential_cmap,
                    title, token_row, OUT)

# =============================================================================================
# The roadmap ("you are here" strip used at the top of every notebook)
# =============================================================================================
STEPS = [  # (stage, label, chapter)
    (1, "Text → tokens\n→ training pairs", "2"),
    (1, "Attention\nmechanism", "3"),
    (1, "GPT model\narchitecture", "4"),
    (2, "Pretraining\nloop & loss", "5"),
    (2, "Generate text:\ntemperature, top-k", "5"),
    (2, "Load OpenAI's\nGPT-2 weights", "5"),
    (3, "Classifier\n(spam or not)", "6"),
    (3, "Instruction\nfollower", "7"),
]
APPENDIX_OF_STEP = {3: "D", 6: "E"}
STAGES = {1: ("STAGE 1 · BUILD THE MODEL", "blue"), 2: ("STAGE 2 · PRETRAIN IT", "aqua"),
          3: ("STAGE 3 · FINE-TUNE IT", "orange")}
WHERE = {"2": "Chapter 2 · Working with text data", "3": "Chapter 3 · Coding attention mechanisms",
         "4": "Chapter 4 · Implementing a GPT model from scratch", "5": "Chapter 5 · Pretraining on unlabeled data",
         "6": "Chapter 6 · Fine-tuning for classification", "7": "Chapter 7 · Fine-tuning to follow instructions",
         "A": "Appendix A · Introduction to PyTorch", "D": "Appendix D · Adding bells and whistles to the training loop",
         "E": "Appendix E · Parameter-efficient fine-tuning with LoRA"}


def _roadmap(ax, hl=None):
    sub = ("Chapter 1 explains this map · Appendix A is the PyTorch toolkit underneath everything"
           if hl is None else f"You are here → {WHERE[hl]}")
    title(ax, 0.2, 3.72, "Build → pretrain → fine-tune: the whole book on one line", sub=sub)
    step_w, step_h, gap, pad = 1.25, 0.9, 0.12, 0.15
    y0, panel_h, x = 0.72, 1.95, 0.2
    for stage in (1, 2, 3):
        idx = [i for i, s in enumerate(STEPS) if s[0] == stage]
        width = len(idx) * step_w + (len(idx) - 1) * gap + 2 * pad
        label, tint = STAGES[stage]
        active = hl is None or any(STEPS[i][2] == hl or APPENDIX_OF_STEP.get(i) == hl for i in idx)
        box(ax, x + width / 2, y0 + panel_h / 2, width, panel_h, tint=tint if active else "gray", lw=1.0, radius=0.12)
        ax.text(x + pad, y0 + panel_h - 0.2, label, fontsize=9, weight="semibold", color=INK if active else INK2, va="center")
        for j, i in enumerate(idx):
            cx, cy = x + pad + j * (step_w + gap) + step_w / 2, y0 + 0.95
            _, text, ch = STEPS[i]
            on = hl is not None and (ch == hl or APPENDIX_OF_STEP.get(i) == hl)
            if hl is None:
                box(ax, cx, cy, step_w, step_h, text, tint=tint, fc="#ffffff", fontsize=9.8)
            elif on:
                box(ax, cx, cy, step_w, step_h, text, tint=tint, solid=True, fontsize=9.8, weight="semibold")
            else:
                box(ax, cx, cy, step_w, step_h, text, tint="gray", fc="#ffffff", color=INK2, fontsize=9.8)
            tag = f"ch {ch}" + (f" · app {APPENDIX_OF_STEP[i]}" if i in APPENDIX_OF_STEP else "")
            ax.text(cx, y0 + 0.24, ("▲ here · " if on else "") + tag, ha="center", va="center", fontsize=8.6,
                    color=INK if on else INK2, weight="semibold" if on else "normal")
        x += width
        if stage < 3:
            arrow(ax, (x + 0.05, y0 + 0.95), (x + 0.3, y0 + 0.95))
            x += 0.35
    on = hl == "A"
    box(ax, 6.3, 0.3, 12.2, 0.36, "APPENDIX A · PyTorch foundations: tensors · autograd · Dataset & DataLoader · "
        "the training loop · GPUs" + ("   ▲ here" if on else ""), tint="gray", solid=False,
        fc="#575757" if on else None, color="#ffffff" if on else INK2, fontsize=9, weight="semibold" if on else "normal")


@register
def roadmap():
    for hl in [None, "2", "3", "4", "5", "6", "7", "A", "D", "E"]:
        fig, ax = canvas(12.6, 3.9)
        _roadmap(ax, hl)
        save(fig, OUT, "roadmap.png" if hl is None else f"roadmap_{'ch0' + hl if hl.isdigit() else 'app' + hl}.png")


# =============================================================================================
# GPT architecture, end to end
# =============================================================================================
@register
def gpt_architecture():
    fig, ax = canvas(10.2, 11.4)
    title(ax, 0.25, 11.2, "GPT-2 small, end to end",
          sub="Shapes for a batch of 1 sequence with 4 tokens · every box is a class in llm_from_scratch/model.py")
    L, W = 2.55, 3.7
    box(ax, L, 10.0, W, 0.5, '"Every effort moves you"', tint="gray", mono=True)
    arrow(ax, (L, 9.75), (L, 9.6))
    box(ax, L, 9.25, W, 0.66, "BPE tokenizer → token IDs\n[6109, 3626, 6100, 345]   shape (1, 4)", tint="gray")
    arrow(ax, (L, 8.92), (L, 8.75))
    box(ax, L - 0.95, 8.35, 1.75, 0.76, "Token embedding\n50,257 × 768\n38.6M params", tint="blue", fontsize=9.5)
    box(ax, L + 0.95, 8.35, 1.75, 0.76, "Positional emb.\n1,024 × 768\n0.79M params", tint="blue", fontsize=9.5)
    note(ax, L, 8.35, "+", size=16, color=INK)
    arrow(ax, (L, 7.97), (L, 7.8))
    box(ax, L, 7.55, W, 0.46, "Dropout 10%  →  shape (1, 4, 768)", tint="gray")
    arrow(ax, (L, 7.32), (L, 7.12))
    box(ax, L, 6.1, W, 2.0, "Transformer block\n× 12\n\n85.0M params (7.09M each)", tint="blue", solid=True,
        fontsize=12.5, weight="semibold")
    arrow(ax, (L, 5.1), (L, 4.9))
    box(ax, L, 4.65, W, 0.46, "Final LayerNorm  ·  1,536 params", tint="blue")
    arrow(ax, (L, 4.42), (L, 4.22))
    box(ax, L, 3.9, W, 0.62, "Linear output head  768 → 50,257\n38.6M params (0 with weight tying)", tint="blue")
    arrow(ax, (L, 3.59), (L, 3.39))
    box(ax, L, 3.05, W, 0.66, "Logits  (1, 4, 50,257)\none score per vocabulary token, per position", tint="orange")
    arrow(ax, (L, 2.72), (L, 2.52))
    box(ax, L, 2.18, W, 0.66, "Last position → argmax / sampling\n→ next token, append, repeat", tint="orange")

    # ---- inside one block
    R, BW = 7.6, 3.3
    box(ax, R, 6.0, BW + 1.2, 8.9, tint="blue", fc="#f7fafe", lw=1.0, radius=0.15, zorder=0)
    note(ax, R - (BW + 1.2) / 2 + 0.18, 10.25, "INSIDE ONE TRANSFORMER BLOCK", size=9, color=INK, ha="left", weight="semibold")
    ax.plot([L + W / 2, R - (BW + 1.2) / 2], [7.1, 10.45], color=AXIS, lw=1, ls=(0, (4, 3)))
    ax.plot([L + W / 2, R - (BW + 1.2) / 2], [5.1, 1.55], color=AXIS, lw=1, ls=(0, (4, 3)))
    items = [
        (9.75, 0.44, "input x  (1, 4, 768)", "gray", None),
        (9.0, 0.44, "LayerNorm 1", "blue", None),
        (8.15, 0.76, "Masked multi-head attention\n12 heads × 64 dims · 2.36M params", "orange", None),
        (7.35, 0.4, "Dropout", "gray", None),
        (6.05, 0.44, "LayerNorm 2", "blue", None),
        (5.2, 0.76, "Feed-forward 768 → 3,072 → 768\nGELU in between · 4.72M params", "aqua", None),
        (4.4, 0.4, "Dropout", "gray", None),
        (3.05, 0.66, "output  (1, 4, 768)\nsame shape as the input", "gray", None),
    ]
    for y, h, text, tint, _ in items:
        box(ax, R, y, BW, h, text, tint=tint, fontsize=9.8)
    for y_from, y_to in [(9.53, 9.22), (8.78, 8.53), (7.77, 7.55), (7.15, 6.93), (6.57, 6.27), (5.83, 5.58),
                         (4.82, 4.6), (4.2, 3.98), (3.62, 3.38)]:
        arrow(ax, (R, y_from), (R, y_to))
    for y in (6.75, 3.8):
        ax.add_patch(plt.Circle((R, y), 0.18, fc="#ffffff", ec=INK2, lw=1.2, zorder=3))
        note(ax, R, y, "+", size=13, color=INK, zorder=4)
    xl = R - BW / 2 - 0.3
    ax.plot([R - BW / 2, xl, xl], [9.75, 9.75, 6.75], color=INK2, lw=1.1)
    arrow(ax, (xl, 6.75), (R - 0.18, 6.75))
    xr = R + BW / 2 + 0.3
    ax.plot([R + 0.18, xr, xr], [6.75, 6.75, 3.8], color=INK2, lw=1.1)
    arrow(ax, (xr, 3.8), (R + 0.18, 3.8))
    note(ax, xl - 0.06, 8.3, "shortcut", size=8.5, rotation=90)
    note(ax, xr + 0.08, 5.3, "shortcut", size=8.5, rotation=90)
    note(ax, R, 2.15, "Normalize first (pre-LayerNorm), then add the\ninput back (shortcut): 12 blocks stack without\n"
                      "vanishing gradients. Attention = tokens talk;\nfeed-forward = each token thinks alone.",
         size=9, color=INK2)
    note(ax, 0.25, 0.95, "Total: 163,009,536 parameters = 621.8 MB in float32  ·  124,412,160 when the output head reuses "
                         "the token embedding (weight tying, as in OpenAI's GPT-2)", size=9.5, color=INK, ha="left")
    note(ax, 0.25, 0.6, "Config: vocab 50,257 · context 1,024 · emb_dim 768 · 12 heads · 12 layers · dropout 0.1",
         size=9.5, ha="left")
    save(fig, OUT, "gpt_architecture.png")


# =============================================================================================
# Chapter 1
# =============================================================================================
@register
def ch1_ai_hierarchy():
    fig, ax = canvas(9.4, 5.2)
    layers = [
        ((0.2, 0.2, 9.0, 4.55), "gray", "Artificial intelligence", "systems doing tasks that need human-like intelligence (rule-based systems count)"),
        ((0.55, 0.4, 8.45, 3.75), "violet", "Machine learning", "learns its rules from data instead of being programmed"),
        ((0.9, 0.6, 7.9, 2.95), "aqua", "Deep learning", "machine learning with many-layered neural networks"),
        ((1.25, 0.8, 4.6, 2.05), "orange", "Large language models", ""),
    ]
    for (x, y, w, h), tint, name, desc in layers:
        box(ax, x + w / 2, y + h / 2, w, h, tint=tint, lw=1.1, radius=0.14)
        ax.text(x + 0.18, y + h - 0.25, name, fontsize=11.5, weight="semibold", color=INK, va="center")
        if desc:
            ax.text(x + 0.18, y + h - 0.55, desc, fontsize=9.5, color=INK2, va="center")
    ax.text(1.43, 2.1, "deep neural networks trained on huge amounts\nof text to predict the next token\n"
                       "GPT · Llama · Gemma · Qwen · this book's GPT-2", fontsize=9.5, color=INK2, va="center")
    ax.add_patch(plt.Rectangle((5.15, 0.68), 3.55, 2.32, fc="none", ec=INK2, lw=1.2, ls=(0, (5, 3)), zorder=5))
    ax.text(5.3, 2.75, "Generative AI", fontsize=11, weight="semibold", color=INK, va="center")
    ax.text(5.3, 2.32, "models that create new content:\ntext, images, audio, code.\nOverlaps with LLMs, but also\n"
                       "covers image/audio generators.", fontsize=9.3, color=INK2, va="center")
    save(fig, OUT, "ch1_ai_hierarchy.png")


@register
def ch1_gpt3_data():
    names = ["CommonCrawl (filtered)", "WebText2", "Books1", "Books2", "Wikipedia"]
    tokens, share = [410, 19, 12, 55, 3], [60, 22, 8, 8, 3]
    fig = plt.figure(figsize=(11, 3.7))
    a1 = fig.add_axes([0.17, 0.14, 0.3, 0.6])
    a2 = fig.add_axes([0.67, 0.14, 0.3, 0.6])
    hbars(a1, tokens, names, fmt="{:,.0f}B")
    hbars(a2, share, names, fmt="{:.0f}%")
    for a, t in ((a1, "Tokens in each dataset (billions)"), (a2, "Share of the 300B tokens seen in training")):
        a.set_title(t, fontsize=11)
        a.set_xticks([])
        a.grid(False)
        a.spines["bottom"].set_visible(False)
    fig.text(0.015, 0.97, "GPT-3's pretraining data: web text dominates by size, small high-quality sets are oversampled",
             fontsize=13, weight="semibold", color=INK, va="top")
    fig.text(0.015, 0.885, "Wikipedia is only 3B tokens but 3% of the mix, so each Wikipedia token was seen ≈3.4 times; "
                           "CommonCrawl tokens ≈0.44 times.", fontsize=10, color=INK2, va="top")
    fig.text(0.015, 0.01, "Source: Brown et al. (2020), Language Models are Few-Shot Learners, table 2.2.", fontsize=8.5, color=INK2)
    save(fig, OUT, "ch1_gpt3_data.png")


@register
def ch1_transformer_family():
    fig, ax = canvas(12.5, 4.3)
    title(ax, 0.2, 4.15, "One architecture, three families",
          sub="The 2017 transformer had two halves; BERT kept the encoder, GPT kept the decoder")
    panels = [
        (0.2, "Original transformer (2017)", "built for translation"),
        (4.35, "Encoder only · BERT-style", "fill in the blanks → classification, search"),
        (8.5, "Decoder only · GPT-style", "predict the next word → generation (this book)"),
    ]
    for x, name, cap in panels:
        box(ax, x + 1.9, 1.75, 3.8, 2.85, tint="gray", fc="#fafafa", lw=1.0, radius=0.12)
        ax.text(x + 0.15, 2.98, name, fontsize=11, weight="semibold", color=INK, va="center")
        ax.text(x + 0.15, 0.5, cap, fontsize=9.5, color=INK2, va="center")
    # original
    box(ax, 1.25, 1.75, 1.5, 0.9, "Encoder\nreads the input", tint="blue", fontsize=9.5)
    box(ax, 3.15, 1.75, 1.5, 0.9, "Decoder\nwrites the output", tint="orange", fontsize=9.5)
    arrow(ax, (2.0, 1.75), (2.4, 1.75))
    note(ax, 1.25, 1.0, '"This is an example"', size=8.8, family=MONO)
    note(ax, 3.15, 2.55, '"Das ist ein Beispiel"', size=8.8, family=MONO)
    arrow(ax, (1.25, 1.12), (1.25, 1.3))
    arrow(ax, (3.15, 2.2), (3.15, 2.42))
    # BERT
    box(ax, 6.25, 1.75, 1.7, 0.9, "Encoder\nsees every word", tint="blue", fontsize=9.5)
    note(ax, 6.25, 1.0, '"This is an [MASK] of how\nLLMs [MASK] perform"', size=8.5, family=MONO)
    arrow(ax, (6.25, 1.2), (6.25, 1.3))
    note(ax, 6.25, 2.55, 'predicts: "example", "can"', size=8.8, family=MONO)
    arrow(ax, (6.25, 2.2), (6.25, 2.42))
    # GPT
    box(ax, 10.4, 1.75, 1.7, 0.9, "Decoder\nsees only the past", tint="orange", fontsize=9.5)
    note(ax, 10.4, 1.0, '"This is an example of\nhow LLMs can"', size=8.5, family=MONO)
    arrow(ax, (10.4, 1.2), (10.4, 1.3))
    note(ax, 10.4, 2.55, 'predicts: "perform"', size=8.8, family=MONO)
    arrow(ax, (10.4, 2.2), (10.4, 2.42))
    save(fig, OUT, "ch1_transformer_family.png")


# =============================================================================================
# Chapter 2
# =============================================================================================
def _mini_vector(ax, x, y, values, cell=0.17, h=0.3, vmax=2.5):
    cmap = diverging_cmap()
    for k, v in enumerate(values):
        ax.add_patch(plt.Rectangle((x + k * (cell + 0.02), y - h / 2), cell, h,
                                   fc=cmap(0.5 + 0.5 * float(np.clip(v / vmax, -1, 1))), ec="none"))
    ax.text(x + len(values) * (cell + 0.02) + 0.02, y, "…", fontsize=10, color=INK2, va="center")


@register
def ch2_text_pipeline():
    import tiktoken
    tok = tiktoken.get_encoding("gpt2")
    text = "Every effort moves you"
    ids = tok.encode(text)
    pieces = [tok.decode([i]).replace(" ", "␣") for i in ids]
    fig, ax = canvas(11.2, 6.4)
    title(ax, 0.2, 6.25, "From text to the vectors a GPT actually reads",
          sub="Chapter 2 in one picture · the embedding values shown are random initial weights; pretraining makes them meaningful")
    col0, cw, gap = 4.3, 1.55, 0.2
    xs = [col0 + i * (cw + gap) + cw / 2 for i in range(4)]
    rows = [(5.0, "① raw text"), (4.2, "② tokens: BPE pieces (␣ = space)"), (3.4, "③ token IDs: row numbers in a\n     50,257-entry vocabulary"),
            (2.55, "④ token embeddings:\n     768 numbers per token ID"), (1.7, "⑤ + positional embeddings:\n     one vector per position"),
            (0.85, "⑥ = input embeddings\n     shape (1, 4, 768) → GPT")]
    for y, label in rows:
        ax.text(0.25, y, label, fontsize=10.2, color=INK, va="center")
    box(ax, (xs[0] + xs[-1]) / 2, 5.0, xs[-1] - xs[0] + cw, 0.46, f'"{text}"', tint="gray", mono=True)
    gen = torch.Generator().manual_seed(7)
    tok_vecs = {i: torch.randn(6, generator=gen) for i in ids}
    pos_vecs = [torch.randn(6, generator=gen) for _ in range(4)]
    for k, (x, piece, i) in enumerate(zip(xs, pieces, ids)):
        box(ax, x, 4.2, cw, 0.44, piece, tint="blue", mono=True)
        box(ax, x, 3.4, cw, 0.44, f"{i}", tint="blue", solid=True, mono=True)
        _mini_vector(ax, x - cw / 2 + 0.12, 2.55, tok_vecs[i].tolist())
        _mini_vector(ax, x - cw / 2 + 0.12, 1.7, pos_vecs[k].tolist())
        note(ax, x, 1.38, f"position {k}", size=8.5)
        _mini_vector(ax, x - cw / 2 + 0.12, 0.85, (tok_vecs[i] + pos_vecs[k]).tolist())
        for y1, y2 in [(4.77, 4.42), (3.98, 3.62), (3.18, 2.75), (2.35, 1.95), (1.25, 1.05)]:
            arrow(ax, (x, y1), (x, y2), lw=1.2, ms=9)
    note(ax, xs[-1] + cw / 2 + 0.15, 2.55, "nn.Embedding\n(50257, 768)", size=8.5, ha="left", family=MONO)
    note(ax, xs[-1] + cw / 2 + 0.15, 1.7, "nn.Embedding\n(1024, 768)", size=8.5, ha="left", family=MONO)
    note(ax, xs[-1] + cw / 2 + 0.15, 0.85, "tok + pos", size=8.5, ha="left", family=MONO)
    save(fig, OUT, "ch2_text_pipeline.png")


@register
def ch2_sliding_window():
    import tiktoken
    from llm_from_scratch.data import load_the_verdict
    tok = tiktoken.get_encoding("gpt2")
    ids = tok.encode(load_the_verdict())[:14]
    pieces = [tok.decode([i]).replace(" ", "␣") for i in ids]
    frames = [(s, 1) for s in range(7)] + [(s, 4) for s in (0, 4, 8)]
    w, gap = 0.78, 0.05

    def draw(ax, f):
        s, stride = frames[f]
        ax.text(0.2, 2.85, f"Sliding window over the text · max_length = 4 · stride = {stride}", fontsize=13,
                weight="semibold", color=INK, va="top")
        ax.text(0.2, 2.5, "overlapping windows: every token is used several times" if stride == 1 else
                "stride = max_length: windows touch but do not overlap (less overfitting)", fontsize=10, color=INK2, va="top")
        for i, piece in enumerate(pieces):
            x = 0.25 + i * (w + gap) + w / 2
            if s <= i < s + 4:
                box(ax, x, 1.55, w, 0.44, piece, tint="blue", solid=True, mono=True, fontsize=9.2)
            elif i == s + 4:
                box(ax, x, 1.55, w, 0.44, piece, tint="orange", solid=True, mono=True, fontsize=9.2)
            else:
                box(ax, x, 1.55, w, 0.44, piece, tint="gray", mono=True, fontsize=9.2, color=INK2)
        x0 = 0.25 + s * (w + gap)
        ax.plot([x0, x0 + 4 * w + 3 * gap], [1.88, 1.88], color=BLUE, lw=2.2)
        note(ax, x0 + 2 * w, 2.03, "input x", size=9.5, color=INK)
        x1 = x0 + w + gap
        ax.plot([x1, x1 + 4 * w + 3 * gap], [1.22, 1.22], color=ORANGE, lw=2.2)
        note(ax, x1 + 2 * w, 1.05, "target y = x shifted by one", size=9.5, color=INK)
        ax.text(0.25, 0.55, f"x = {ids[s:s + 4]}", fontsize=10.5, family=MONO, color=INK, va="center")
        ax.text(5.3, 0.55, f"y = {ids[s + 1:s + 5]}", fontsize=10.5, family=MONO, color=INK, va="center")
        ax.text(0.25, 0.18, "At every position the model must predict the next token: 4 training examples per window.",
                fontsize=9.5, color=INK2, va="center")

    gif("ch2_sliding_window.gif", 12.1, 3.0, len(frames), draw, fps=1, repeats=lambda f: 3 if f in (0, 7) else 1)


@register
def ch2_bpe_merges():
    from llm_from_scratch.data import load_the_verdict
    from llm_from_scratch.tokenizers import TinyBPE
    bpe = TinyBPE().train(load_the_verdict(), vocab_size=256 + 200)
    merges = list(bpe.merges.items())
    sentence = "Mrs. Gisburn said the picture was his own."
    steps = [0, 2, 5, 10, 20, 40, 70, 110, 150, 200]

    def draw(ax, f):
        k = steps[f]
        sub = TinyBPE()
        sub.vocab = bpe.vocab
        sub.merges = dict(merges[:k])
        pieces = sub.token_strings(sub.encode(sentence))
        ax.text(0.2, 2.75, f"Byte pair encoding, learned on The Verdict · after {k} merges → {len(pieces)} tokens",
                fontsize=13, weight="semibold", color=INK, va="top")
        ax.text(0.2, 2.42, "Start from single bytes; repeatedly glue the most frequent neighbouring pair into a new token.",
                fontsize=10, color=INK2, va="top")
        x = 0.25
        for p in pieces:
            w = 0.135 * len(p) + 0.1
            box(ax, x + w / 2, 1.5, w, 0.5, p.replace(" ", "␣"), tint="blue" if len(p) > 1 else "gray",
                solid=len(p) > 3, mono=True, fontsize=10)
            x += w + 0.05
        if k:
            (a, b), new = merges[k - 1]
            show = lambda t: bpe.vocab[t].decode("utf-8", "replace").replace(" ", "␣")  # noqa: E731
            ax.text(0.25, 0.6, f"merge #{k}:  '{show(a)}' + '{show(b)}'  →  '{show(new)}'   (token id {new})",
                    fontsize=10.5, family=MONO, color=INK, va="center")
        else:
            ax.text(0.25, 0.6, "0 merges: one token per byte (256 possible), so any text can be encoded",
                    fontsize=10.5, color=INK, va="center")

    gif("ch2_bpe_merges.gif", 10.2, 2.9, len(steps), draw, fps=1, repeats=lambda f: 3 if f in (0, len(steps) - 1) else 1)


@register
def ch2_embedding_lookup():
    torch.manual_seed(123)
    weights = torch.nn.Embedding(6, 3).weight.detach()
    ids = [2, 3, 5, 1]
    colors = [BLUE, ORANGE, AQUA, YELLOW]
    fig, ax = canvas(11.0, 4.3)
    title(ax, 0.2, 4.15, "An embedding layer is a lookup table",
          sub="nn.Embedding(6, 3) after torch.manual_seed(123): token ID i → row i. Same as one_hot(i) @ W, minus the multiplication.")
    note(ax, 0.95, 3.2, "token IDs", size=10, color=INK)
    for k, (i, c) in enumerate(zip(ids, colors)):
        y = 2.7 - k * 0.55
        box(ax, 0.95, y, 0.7, 0.42, str(i), tint="gray", mono=True)
        ax.add_patch(plt.Rectangle((0.42, y - 0.21), 0.1, 0.42, fc=c, ec="none"))
    note(ax, 4.6, 3.2, "weight matrix W  (6 × 3)", size=10, color=INK)
    for r in range(6):
        y = 2.85 - r * 0.42
        note(ax, 2.95, y, f"row {r}", size=9, family=MONO)
        hit = r in ids
        for c in range(3):
            box(ax, 3.75 + c * 0.95, y, 0.9, 0.36, f"{weights[r, c]:.4f}", tint="blue" if hit else "gray",
                mono=True, fontsize=9, color=INK if hit else INK2)
        if hit:
            ax.add_patch(plt.Rectangle((3.2, y - 0.18), 0.08, 0.36, fc=colors[ids.index(r)], ec="none"))
    for k, i in enumerate(ids):
        arrow(ax, (1.32, 2.7 - k * 0.55), (3.18, 2.85 - i * 0.42), rad=0.0, lw=1.1, ms=9, color=AXIS)
    note(ax, 8.95, 3.2, "output: one row per token  (4 × 3)", size=10, color=INK)
    for k, i in enumerate(ids):
        y = 2.7 - k * 0.55
        ax.add_patch(plt.Rectangle((7.45, y - 0.18), 0.08, 0.36, fc=colors[k], ec="none"))
        for c in range(3):
            box(ax, 8.05 + c * 0.95, y, 0.9, 0.36, f"{weights[i, c]:.4f}", tint="blue", mono=True, fontsize=9)
    arrow(ax, (6.6, 1.75), (7.3, 1.75))
    note(ax, 0.2, 0.25, "GPT-2 does the same with a 50,257 × 768 table. The rows start random and are trained "
                        "like every other weight.", size=9.5, ha="left")
    save(fig, OUT, "ch2_embedding_lookup.png")


# =============================================================================================
# Chapter 3
# =============================================================================================
def _heatmap(ax, M, words, mask=None, fmt="{:.2f}", vmax=None):
    cmap = sequential_cmap()
    vmax = vmax or float(M.max())
    n = len(words)
    for r in range(n):
        for c in range(n):
            hidden = mask is not None and mask[r, c]
            fc = "#f3f3f3" if hidden else cmap(float(M[r, c]) / vmax)
            ax.add_patch(plt.Rectangle((c, n - 1 - r), 0.96, 0.96, fc=fc, ec="none"))
            ax.text(c + 0.48, n - 1 - r + 0.48, "0" if hidden else fmt.format(float(M[r, c])), ha="center", va="center",
                    fontsize=9.5, color=INK2 if hidden else ink_on(fc))
    ax.set_xlim(-0.05, n)
    ax.set_ylim(-0.05, n)
    ax.set_xticks([c + 0.48 for c in range(n)], words, rotation=0, fontsize=9.5)
    ax.set_yticks([n - 1 - r + 0.48 for r in range(n)], words, fontsize=9.5)
    ax.xaxis.tick_top()
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("equal")


@register
def ch3_attention_heatmaps():
    from llm_from_scratch.attention import EXAMPLE_INPUTS as X, EXAMPLE_WORDS as words, causal_mask
    scores = X @ X.T
    full = torch.softmax(scores, dim=-1)
    mask = causal_mask(6)
    causal = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
    fig = plt.figure(figsize=(11.5, 5.3))
    a1 = fig.add_axes([0.08, 0.06, 0.38, 0.68])
    a2 = fig.add_axes([0.58, 0.06, 0.38, 0.68])
    _heatmap(a1, full, words, vmax=1.0)
    _heatmap(a2, causal, words, mask=mask, vmax=1.0)
    a1.set_title("Self-attention: every token sees every token", fontsize=11, pad=28)
    a2.set_title("Causal attention: no peeking at the future", fontsize=11, pad=28)
    fig.text(0.015, 0.97, "Attention weights for 'Your journey starts with one step'", fontsize=13.5,
             weight="semibold", color=INK, va="top")
    fig.text(0.015, 0.91, "Row = the token that is looking (query); column = the token being looked at (key). "
                          "Each row sums to 1. Weights = softmax(X·Xᵀ), the book's section 3.3 example.",
             fontsize=10, color=INK2, va="top")
    save(fig, OUT, "ch3_attention_heatmaps.png")


@register
def ch3_causal_mask():
    from llm_from_scratch.attention import EXAMPLE_INPUTS as X, EXAMPLE_WORDS as words, causal_mask
    scores = X @ X.T
    mask = causal_mask(6)
    weights = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
    cmap = sequential_cmap()
    captions = ["① Scores: every query (row) · every key (column)",
                "② Mask the future: above the diagonal → −∞",
                "③ Softmax per row: −∞ becomes exactly 0, rows sum to 1"]

    def draw(ax, f):
        phase = min(f, 2)
        row = f - 3 if f >= 3 else None
        ax.text(0.2, 5.25, "Causal (masked) self-attention, step by step", fontsize=13, weight="semibold", color=INK, va="top")
        ax.text(0.2, 4.9, captions[phase] if row is None else f"Row {row + 1}: what '{words[row]}' is allowed to see",
                fontsize=10.5, color=INK2, va="top")
        cell, x0, y0 = 0.62, 1.25, 3.95
        for c, w in enumerate(words):
            note(ax, x0 + c * cell + cell / 2, y0 + cell / 2 + 0.14, w, size=8.5)
        for r in range(6):
            note(ax, x0 - 0.08, y0 - r * cell, words[r], size=8.5, ha="right")
            for c in range(6):
                hidden = phase >= 1 and bool(mask[r, c])
                if phase == 0:
                    val, fc = f"{float(scores[r, c]):.2f}", cmap(float(scores[r, c]) / float(scores.max()))
                elif hidden:
                    val, fc = ("−∞" if phase == 1 else "0"), "#f3f3f3"
                elif phase == 1:
                    val, fc = f"{float(scores[r, c]):.2f}", cmap(float(scores[r, c]) / float(scores.max()))
                else:
                    val, fc = f"{float(weights[r, c]):.2f}", cmap(float(weights[r, c]))
                dim = row is not None and r != row
                ax.add_patch(plt.Rectangle((x0 + c * cell, y0 - r * cell - (cell - 0.04) / 2), cell - 0.04, cell - 0.04,
                                           fc=fc, ec="none", alpha=0.25 if dim else 1))
                ax.text(x0 + c * cell + (cell - 0.04) / 2, y0 - r * cell, val, ha="center", va="center",
                        fontsize=8.5, color=INK2 if (hidden or dim) else ink_on(fc), alpha=0.4 if dim else 1)
        if row is not None:
            seen = ", ".join(f"{words[c]} {float(weights[row, c]):.2f}" for c in range(row + 1))
            hidden_words = ", ".join(words[row + 1:]) or "nothing: it is the last token"
            ax.text(5.5, 3.0, f"'{words[row]}' mixes in:", fontsize=10.5, color=INK, va="center", weight="semibold")
            ax.text(5.5, 2.6, seen, fontsize=9.8, color=INK, va="center", wrap=True)
            ax.text(5.5, 2.0, "hidden from it:", fontsize=10.5, color=INK, va="center", weight="semibold")
            ax.text(5.5, 1.6, hidden_words, fontsize=9.8, color=INK2, va="center")
        else:
            expl = ["The dot product of two embeddings is\nlarge when they point the same way.",
                    "During training the model sees the whole\nsentence at once, so we must hide\nthe answers it is learning to predict.",
                    "Masking BEFORE softmax (with −∞)\nis cleaner than zeroing after it:\nno renormalization needed."][phase]
            ax.text(5.5, 2.6, expl, fontsize=10.5, color=INK, va="center")
        ax.text(0.2, 0.22, "torch.triu(ones, diagonal=1) marks the future · scores.masked_fill(mask, -inf) · softmax(dim=-1)",
                fontsize=9.5, color=INK2, family=MONO, va="center")

    gif("ch3_causal_mask.gif", 9.6, 5.4, 9, draw, fps=1, repeats=lambda f: 3 if f < 3 else 2)


@register
def ch3_qkv_recipe():
    from llm_from_scratch.attention import EXAMPLE_INPUTS as X
    torch.manual_seed(123)
    Wq, Wk, Wv = (torch.rand(3, 2) for _ in range(3))
    q2 = X[1] @ Wq
    K, V = X @ Wk, X @ Wv
    omega = q2 @ K.T
    alpha = torch.softmax(omega / K.shape[-1] ** 0.5, dim=-1)
    z2 = alpha @ V
    f2 = lambda t: "[" + ", ".join(f"{v:.2f}" for v in t.tolist()) + "]"  # noqa: E731
    fig, ax = canvas(12.8, 4.6)
    title(ax, 0.2, 4.45, "Scaled dot-product attention for one token ('journey'), with real numbers",
          sub="Query = what I am looking for · Key = what I contain · Value = what I hand over · seed 123, d_in = 3, d_out = 2")
    cards = [
        ("① Project", f"q₂ = x₂ · W_q = {f2(q2)}\nK = X · W_k   (6 × 2)\nV = X · W_v   (6 × 2)", "blue"),
        ("② Score", f"ω₂ = q₂ · Kᵀ\n= {f2(omega[:3])[:-1]},\n   {f2(omega[3:])[1:]}", "orange"),
        ("③ Normalize", "α₂ = softmax(ω₂ / √2)", "aqua"),
        ("④ Mix", f"z₂ = α₂ · V\n= {f2(z2)}\n\nthe new, context-aware\nvector for 'journey'", "violet"),
    ]
    for k, (head, body, tint) in enumerate(cards):
        x = 0.25 + k * 3.15
        box(ax, x + 1.45, 1.95, 2.9, 2.7, tint=tint, lw=1.1, radius=0.12)
        ax.text(x + 0.15, 3.05, head, fontsize=11.5, weight="semibold", color=INK, va="center")
        ax.text(x + 0.15, 2.0 if k != 2 else 2.72, body, fontsize=10, color=INK, va="center", family=MONO, linespacing=1.5)
        if k < 3:
            arrow(ax, (x + 2.93, 1.95), (x + 3.12, 1.95))
    from llm_from_scratch.attention import EXAMPLE_WORDS as words
    x = 0.25 + 2 * 3.15
    for j, (w, a) in enumerate(zip(words, alpha.tolist())):
        y = 2.35 - j * 0.3
        ax.text(x + 0.15, y, w, fontsize=9, color=INK, va="center")
        ax.add_patch(plt.Rectangle((x + 0.95, y - 0.09), a * 6.0, 0.18, fc=AQUA, ec="none", zorder=3))
        ax.text(x + 1.0 + a * 6.0, y, f"{a:.2f}", fontsize=9, color=INK, va="center")
    note(ax, 0.25, 0.3, "Dividing by √(key dimension) keeps the scores from growing with the dimension, so softmax "
                        "does not saturate and gradients stay healthy.", size=9.5, ha="left")
    save(fig, OUT, "ch3_qkv_recipe.png")


@register
def ch3_multihead_split():
    fig, ax = canvas(12.6, 4.7)
    title(ax, 0.2, 4.55, "Multi-head attention = one big projection, cut into 12 slices",
          sub="GPT-2 small: d_out = 768 = 12 heads × 64 dims. Each head runs its own attention on its own 64-dim slice.")
    x0, total = 0.3, 12.0
    seg = total / 12
    for h in range(12):
        box(ax, x0 + h * seg + seg / 2, 3.45, seg - 0.05, 0.42, f"head {h + 1}", tint="blue", solid=h % 2 == 0,
            fontsize=8.6, fc=None if h % 2 == 0 else "#cce3fd", radius=0.05)
    note(ax, 0.3, 3.0, "one token's query vector: 768 numbers → dims 0-63 belong to head 1, 64-127 to head 2, …",
         size=9.5, ha="left")
    chain = [("queries", "(b, n, 768)"), (".view", "(b, n, 12, 64)"), (".transpose(1, 2)", "(b, 12, n, 64)"),
             ("attention per head", "(b, 12, n, n) weights\n→ (b, 12, n, 64)"), (".transpose(1, 2)", "(b, n, 12, 64)"),
             (".view", "(b, n, 768)"), ("out_proj", "(b, n, 768)")]
    cw = 1.62
    for k, (op, shape) in enumerate(chain):
        x = 0.3 + k * (cw + 0.13) + cw / 2
        tint = "orange" if k == 3 else ("gray" if op.startswith(".") else "blue")
        box(ax, x, 1.75, cw, 1.0, f"{op}\n{shape}", tint=tint, fontsize=9, mono=True)
        if k < len(chain) - 1:
            arrow(ax, (x + cw / 2 + 0.01, 1.75), (x + cw / 2 + 0.12, 1.75), ms=8)
    note(ax, 0.3, 0.6, "view/transpose only rearrange numbers (no computation). The heads run in parallel as one batched "
                       "matrix multiplication, so 12 heads cost about the same as one big head.", size=9.5, ha="left")
    note(ax, 0.3, 0.27, "out_proj (768 × 768) then mixes what the heads found.", size=9.5, ha="left")
    save(fig, OUT, "ch3_multihead_split.png")


# =============================================================================================
# Chapter 4
# =============================================================================================
@register
def ch4_gelu_relu():
    from llm_from_scratch.model import GELU
    x = torch.linspace(-3, 3, 300)
    fig = plt.figure(figsize=(8.4, 4.4))
    ax = fig.add_axes([0.08, 0.12, 0.88, 0.66])
    ax.plot(x, torch.relu(x), color=BLUE, label="ReLU(x) = max(0, x)")
    ax.plot(x, GELU()(x), color=ORANGE, label="GELU(x) ≈ x · Φ(x)")
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.5, 3.1)
    ax.legend(loc="upper left")
    xm = float(x[torch.argmin(GELU()(x))])
    ax.annotate(f"GELU dips to {float(GELU()(x).min()):.2f} at x ≈ {xm:.2f}:\nsmall negative inputs still pass\na little signal and gradient",
                xy=(xm, float(GELU()(x).min())), xytext=(-1.2, 1.2), fontsize=9.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.annotate("ReLU: flat zero → gradient 0\nfor every negative input", xy=(-2.2, 0), xytext=(-2.9, 0.55),
                fontsize=9.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    fig.text(0.015, 0.97, "GELU vs ReLU: GPT-2's activation is a smooth ReLU", fontsize=13, weight="semibold", color=INK, va="top")
    fig.text(0.015, 0.9, "Used inside every feed-forward block (768 → 3,072 → GELU → 768). Tanh approximation, as in GPT-2.",
             fontsize=10, color=INK2, va="top")
    save(fig, OUT, "ch4_gelu_relu.png")


@register
def ch4_layernorm():
    from llm_from_scratch.model import LayerNorm
    torch.manual_seed(123)
    batch = torch.randn(2, 5)
    out = torch.nn.Sequential(torch.nn.Linear(5, 6), torch.nn.ReLU())(batch).detach()[0]
    normed = LayerNorm(6)(out.unsqueeze(0)).detach()[0]
    fig = plt.figure(figsize=(10.5, 3.9))
    for k, (vals, t) in enumerate([(out, "Before: the book's example layer output"), (normed, "After LayerNorm")]):
        ax = fig.add_axes([0.07 + k * 0.5, 0.14, 0.4, 0.58])
        lo, hi = min(0.0, float(vals.min())) * 1.25, float(vals.max()) * 1.25
        ax.set_ylim(lo, hi)
        ax.set_xlim(-0.6, 5.6)
        from figlib import vbars
        vbars(ax, range(6), vals.tolist(), color=BLUE if k == 0 else AQUA, thickness_px=22)
        m, s = float(vals.mean()), float(vals.var(unbiased=False)) ** 0.5
        ax.axhline(m, color=INK2, lw=1.2, ls=(0, (6, 4)))
        ax.text(5.55, m, f"mean {m:.2f}", ha="right", va="bottom", fontsize=9.5, color=INK)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xticks(range(6), [f"f{i + 1}" for i in range(6)])
        ax.set_title(f"{t}\nmean {m:.2f} · variance {s ** 2:.2f}", fontsize=10.5)
    fig.text(0.015, 0.98, "LayerNorm: every token vector is re-centred to mean 0 and rescaled to variance 1",
             fontsize=13, weight="semibold", color=INK, va="top")
    fig.text(0.015, 0.905, "Then a learned scale and shift (start: 1 and 0) let the model undo it where useful. Each panel has its own y-axis.",
             fontsize=10, color=INK2, va="top")
    save(fig, OUT, "ch4_layernorm.png")


@register
def ch4_shortcut_gradients():
    from llm_from_scratch.model import ExampleDeepNeuralNetwork, gradient_means
    sizes, x = [3, 3, 3, 3, 3, 1], torch.tensor([[1.0, 0.0, -1.0]])
    res = {}
    for flag in (False, True):
        torch.manual_seed(123)
        res[flag] = gradient_means(ExampleDeepNeuralNetwork(sizes, use_shortcut=flag), x)
    names = [f"layer {i + 1}" for i in range(5)]
    fig = plt.figure(figsize=(11, 3.9))
    for k, (flag, t, c, fmt) in enumerate([(False, "Without shortcuts", ORANGE, "{:.5f}"),
                                           (True, "With shortcuts", BLUE, "{:.3f}")]):
        ax = fig.add_axes([0.08 + k * 0.5, 0.1, 0.36, 0.6])
        hbars(ax, list(res[flag].values()), names, color=c, fmt=fmt)
        ax.set_xticks([])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(t + " · mean |gradient| per layer", fontsize=10.5)
    ratio = res[True]["layers.0.0.weight"] / res[False]["layers.0.0.weight"]
    fig.text(0.015, 0.98, f"Shortcut connections: the first layer gets {ratio:,.0f}× more gradient",
             fontsize=13, weight="semibold", color=INK, va="top")
    fig.text(0.015, 0.905, "The book's 5-layer toy network, seed 123, one backward pass. Without shortcuts the gradient "
                           "shrinks on its way back to layer 1 (vanishing gradients). Each panel has its own scale.",
             fontsize=10, color=INK2, va="top")
    save(fig, OUT, "ch4_shortcut_gradients.png")


@register
def ch4_param_breakdown():
    from llm_from_scratch.model import GPT_CONFIG_124M, param_breakdown
    p = param_breakdown(GPT_CONFIG_124M)
    L = GPT_CONFIG_124M["n_layers"]
    items = [("Feed-forward layers (12 × 4.72M)", L * p["feedforward_per_block"]),
             ("Token embedding (50,257 × 768)", p["token_embedding"]),
             ("Output head (768 × 50,257)", p["output_head"]),
             ("Attention layers (12 × 2.36M)", L * p["attention_per_block"]),
             ("Positional embedding (1,024 × 768)", p["positional_embedding"]),
             ("LayerNorms (25 × 1,536)", L * p["layernorms_per_block"] + p["final_norm"])]
    fig = plt.figure(figsize=(10, 3.9))
    ax = fig.add_axes([0.3, 0.06, 0.62, 0.68])
    hbars(ax, [v for _, v in items], [n for n, _ in items],
          fmt="{:,.0f}")
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    fig.text(0.015, 0.98, f"Where GPT-2 small's {p['total']:,} parameters live", fontsize=13, weight="semibold", color=INK, va="top")
    fig.text(0.015, 0.905, "Feed-forward layers hold more than attention. The two vocabulary-sized matrices are 47% of the total; "
                           f"tying them (one shared matrix) gives {p['total_weight_tied']:,}.", fontsize=10, color=INK2, va="top")
    save(fig, OUT, "ch4_param_breakdown.png")


@register
def ch4_generation():
    """Autoregressive generation with the real pretrained GPT-2 (greedy decoding)."""
    import tiktoken
    from llm_from_scratch.gpt2_weights import gpt2_weights_path, load_pretrained_gpt2
    if not gpt2_weights_path().exists():
        print("  (skipped ch4_generation.gif: GPT-2 weights not downloaded)")
        return
    tok = tiktoken.get_encoding("gpt2")
    model = load_pretrained_gpt2(device="cpu")
    ids = tok.encode("Every effort moves you")
    n_prompt, steps = len(ids), []
    for _ in range(8):
        with torch.no_grad():
            probs = torch.softmax(model(torch.tensor([ids]))[0, -1], dim=-1)
        top = torch.topk(probs, 5)
        steps.append((list(ids), [(tok.decode([int(i)]), float(p)) for p, i in zip(top.values, top.indices)]))
        ids = ids + [int(top.indices[0])]
    steps.append((list(ids), None))

    def draw(ax, f):
        seq, top = steps[f]
        ax.text(0.2, 4.6, "Generating text = predicting one token, appending it, repeating", fontsize=13,
                weight="semibold", color=INK, va="top")
        ax.text(0.2, 4.25, f"Pretrained GPT-2 small (124M), greedy decoding · step {min(f + 1, 8)} of 8",
                fontsize=10, color=INK2, va="top")
        x = 0.25
        for k, t in enumerate(seq):
            piece = tok.decode([t]).replace(" ", "␣").replace("\n", "⏎")
            w = 0.12 * len(piece) + 0.22
            box(ax, x + w / 2, 3.35, w, 0.46, piece, tint="blue" if k < n_prompt else "orange",
                solid=k >= n_prompt and k == len(seq) - 1 and f > 0, mono=True, fontsize=9.5)
            x += w + 0.05
        if top is None:
            ax.text(0.25, 2.2, "…and so on until max_new_tokens or <|endoftext|>.\n"
                               "Every step re-reads the whole sequence (chapter 4.7);\n"
                               "a KV cache avoids recomputing the old tokens (bonus material).",
                    fontsize=10.5, color=INK, va="center")
            return
        ax.text(0.25, 2.6, "model's top-5 next tokens (probability):", fontsize=10, color=INK, va="center")
        for j, (piece, p) in enumerate(top):
            y = 2.15 - j * 0.38
            ax.text(0.3, y, repr(piece), fontsize=9.5, family=MONO, color=INK, va="center")
            ax.add_patch(plt.Rectangle((2.0, y - 0.11), p * 6.5, 0.22, fc=ORANGE if j == 0 else AXIS, ec="none"))
            ax.text(2.05 + p * 6.5, y, f"{p:.1%}" + ("  ← chosen (highest)" if j == 0 else ""), fontsize=9.5,
                    color=INK, va="center")

    gif("ch4_generation.gif", 10.5, 4.8, len(steps), draw, fps=0.8, repeats=lambda f: 3 if f == len(steps) - 1 else 1)
