"""Figures for the 'train' half of the book: chapters 5-7 and appendices A, D, E."""
from __future__ import annotations

import textwrap

import torch

from figlib import (AQUA, AXIS, BLUE, INK, INK2, MONO, ORANGE, OUT, arrow, box, canvas, hbars, note, plt,
                    register, save, title, vbars)


# =============================================================================================
# Chapter 5
# =============================================================================================
@register
def ch5_loss_pipeline():
    from llm_from_scratch.model import GPT_CONFIG_124M, GPTModel
    torch.manual_seed(123)
    model = GPTModel({**GPT_CONFIG_124M, "context_length": 256}).eval()
    inputs = torch.tensor([[16833, 3626, 6100], [40, 1107, 588]])
    targets = torch.tensor([[3626, 6100, 345], [1107, 588, 11311]])
    with torch.no_grad():
        logits = model(inputs)
    probas = torch.softmax(logits, dim=-1)
    p = torch.stack([probas[b, torch.arange(3), targets[b]] for b in range(2)])
    logp = torch.log(p).flatten()
    loss = -logp.mean()
    e = lambda v: f"{v:.1e}"  # noqa: E731
    fig, ax = canvas(13.2, 4.3)
    title(ax, 0.2, 4.15, "Cross-entropy loss, computed by hand (untrained GPT-2-size model, seed 123)",
          sub='Two texts: "every effort moves" → " effort moves you" and "I really like" → " really like chocolate"')
    cards = [
        ("① logits", "model(inputs)\nshape (2, 3, 50257)\n2 texts × 3 positions\n× vocabulary"),
        ("② softmax", "probabilities\nevery row sums to 1"),
        ("③ pick targets", "p(correct next token)\n" + ", ".join(map(e, p[0].tolist())) + "\n" + ", ".join(map(e, p[1].tolist()))),
        ("④ log", "log p\n" + ", ".join(f"{v:.2f}" for v in logp[:3].tolist()) + "\n" + ", ".join(f"{v:.2f}" for v in logp[3:].tolist())),
        ("⑤ −mean", f"loss = −mean(log p)\n= {loss:.4f}"),
        ("⑥ perplexity", f"exp(loss)\n= {torch.exp(loss):,.0f}\n≈ 'unsure between\n~{torch.exp(loss):,.0f} tokens'"),
    ]
    cw = 2.0
    for k, (head, body) in enumerate(cards):
        x = 0.25 + k * (cw + 0.18) + cw / 2
        box(ax, x, 1.95, cw, 2.1, tint="orange" if k >= 4 else "blue", lw=1.0, radius=0.1)
        ax.text(x - cw / 2 + 0.12, 2.8, head, fontsize=11, weight="semibold", color=INK, va="center")
        ax.text(x - cw / 2 + 0.12, 1.75, body, fontsize=9.2, color=INK, va="center", family=MONO, linespacing=1.4)
        if k < len(cards) - 1:
            arrow(ax, (x + cw / 2 + 0.01, 1.95), (x + cw / 2 + 0.17, 1.95), ms=9)
    note(ax, 0.25, 0.5, "Random guessing gives p ≈ 1/50,257 → loss ≈ ln(50,257) = 10.82. Training pushes p(target) → 1, "
                        "so log p → 0 and the loss → 0.", size=9.8, ha="left", color=INK)
    note(ax, 0.25, 0.18, "torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten()) does ② to ⑤ in one call.",
         size=9.5, ha="left", family=MONO)
    save(fig, OUT, "ch5_loss_pipeline.png")


def _temperature_axes(ax, T, words, logits, show_title=True):
    probs = torch.softmax(logits / T, dim=-1).tolist()
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.6, len(words) - 0.4)
    ax.set_xticks(range(len(words)), words, rotation=40, ha="right", fontsize=9)
    ax.set_yticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
    vbars(ax, range(len(words)), probs, color=BLUE, thickness_px=16)
    for i in (words.index("forward"), words.index("pizza")):
        ax.text(i, probs[i] + 0.03, f"{probs[i]:.1%}", ha="center", va="bottom", fontsize=9, color=INK)
    if show_title:
        ax.set_title({0.1: "T = 0.1 · sharper (≈ greedy)", 1: "T = 1 · the model's own odds",
                      5: "T = 5 · flatter (more random)"}.get(T, f"T = {T:.2f}"), fontsize=10.5)


@register
def ch5_temperature():
    from matplotlib.animation import PillowWriter
    from llm_from_scratch.generation import TOY_LOGITS, TOY_VOCAB
    words = list(TOY_VOCAB)
    fig = plt.figure(figsize=(12, 3.9))
    for k, T in enumerate([0.1, 1, 5]):
        _temperature_axes(fig.add_axes([0.05 + k * 0.33, 0.2, 0.27, 0.52]), T, words, TOY_LOGITS)
    fig.text(0.015, 0.98, "Temperature rescales the logits before softmax: probabilities = softmax(logits / T)",
             fontsize=13, weight="semibold", color=INK, va="top")
    fig.text(0.015, 0.905, "The book's toy vocabulary after 'every effort moves you'. Low T: always 'forward'. "
                           "High T: even 'pizza' gets picked sometimes.", fontsize=10, color=INK2, va="top")
    save(fig, OUT, "ch5_temperature.png")

    temps = [0.1 * (50 ** (i / 15)) for i in range(16)]
    temps = temps + temps[-2:0:-1]
    fig = plt.figure(figsize=(7.5, 4.2))
    ax = fig.add_axes([0.1, 0.24, 0.86, 0.56])
    writer = PillowWriter(fps=4)
    with writer.saving(fig, str(OUT / "ch5_temperature.gif"), 90):
        for T in temps:
            ax.clear()
            _temperature_axes(ax, T, words, TOY_LOGITS, show_title=False)
            ax.set_title(f"temperature T = {T:.2f}", fontsize=12)
            fig.texts.clear()
            fig.text(0.02, 0.97, "softmax(logits / T) as T goes from 0.1 to 5 and back", fontsize=12,
                     weight="semibold", color=INK, va="top")
            writer.grab_frame()
    plt.close(fig)
    print("  wrote ch5_temperature.gif")


@register
def ch5_topk():
    from llm_from_scratch.generation import TOY_LOGITS, TOY_VOCAB, top_k_filter
    words = list(TOY_VOCAB)
    kth = torch.topk(TOY_LOGITS, 3).values[-1].item()
    probs = torch.softmax(top_k_filter(TOY_LOGITS, 3), dim=-1).tolist()
    fig = plt.figure(figsize=(11.5, 4.0))
    a1 = fig.add_axes([0.06, 0.2, 0.4, 0.52])
    a2 = fig.add_axes([0.56, 0.2, 0.4, 0.52])
    keep = [v >= kth for v in TOY_LOGITS.tolist()]
    a1.axhline(kth, color=INK2, lw=1.2, ls=(0, (6, 4)))
    a1.text(8.4, kth + 0.25, f"3rd-best logit = {kth:.2f}", ha="right", fontsize=9.5, color=INK)
    for i, v in enumerate(TOY_LOGITS.tolist()):
        a1.plot([i, i], [0, v], color=BLUE if keep[i] else AXIS, lw=1.6)
        a1.plot(i, v, "o", ms=7, color=BLUE if keep[i] else AXIS, mec="#ffffff", mew=1.4)
    a1.axhline(0, color=AXIS, lw=1)
    a1.set_xticks(range(9), words, rotation=40, ha="right", fontsize=9)
    a1.set_xlim(-0.6, 8.6)
    a1.set_title("Logits: keep the top 3, set the rest to −∞", fontsize=10.5)
    a2.set_ylim(0, 0.75)
    a2.set_xlim(-0.6, 8.6)
    a2.set_xticks(range(9), words, rotation=40, ha="right", fontsize=9)
    a2.set_yticks([0, 0.25, 0.5, 0.75], ["0%", "25%", "50%", "75%"])
    vbars(a2, range(9), probs, color=BLUE, thickness_px=16)
    for i, pr in enumerate(probs):
        if pr > 0:
            a2.text(i, pr + 0.02, f"{pr:.1%}", ha="center", va="bottom", fontsize=9, color=INK)
    a2.set_title("After softmax: only 3 candidates can be sampled", fontsize=10.5)
    fig.text(0.015, 0.98, "Top-k sampling (k = 3) cuts off the long tail of unlikely tokens", fontsize=13,
             weight="semibold", color=INK, va="top")
    fig.text(0.015, 0.905, "Combine with temperature: top-k decides WHO may be picked, temperature decides HOW evenly. "
                           "The book's chapter 5 uses top_k = 25, T = 1.4 for the trained model.", fontsize=10, color=INK2, va="top")
    save(fig, OUT, "ch5_topk.png")


@register
def ch5_weight_mapping():
    rows = [
        ("wte.weight  (50257, 768)", "tok_emb.weight  +  out_head.weight", "copy (twice: weight tying)"),
        ("wpe.weight  (1024, 768)", "pos_emb.weight", "copy"),
        ("h.i.ln_1.weight / .bias", "trf_blocks[i].norm1.scale / .shift", "copy (renamed)"),
        ("h.i.attn.c_attn.weight  (768, 2304)", "att.W_query / W_key / W_value .weight", "split in 3, transpose each"),
        ("h.i.attn.c_attn.bias  (2304,)", "att.W_query / W_key / W_value .bias", "split in 3"),
        ("h.i.attn.c_proj.weight  (768, 768)", "att.out_proj.weight", "transpose"),
        ("h.i.ln_2.weight / .bias", "trf_blocks[i].norm2.scale / .shift", "copy (renamed)"),
        ("h.i.mlp.c_fc.weight  (768, 3072)", "ff.layers[0].weight  (3072, 768)", "transpose"),
        ("h.i.mlp.c_proj.weight  (3072, 768)", "ff.layers[2].weight  (768, 3072)", "transpose"),
        ("ln_f.weight / .bias", "final_norm.scale / .shift", "copy (renamed)"),
        ("h.i.attn.bias  (1, 1, 1024, 1024)", "not loaded: GPT-2's stored causal mask", "skip"),
    ]
    fig, ax = canvas(13.0, 6.9)
    title(ax, 0.2, 6.75, "Loading OpenAI's GPT-2 into our GPTModel: a renaming job with two twists",
          sub="Twist 1: Q, K and V are stored as ONE matrix (c_attn) → split it in 3. Twist 2: OpenAI's Conv1D stores (in, out), "
              "nn.Linear stores (out, in) → transpose. Needs qkv_bias=True.")
    note(ax, 2.95, 5.75, "Hugging Face safetensors key", size=10, color=INK, weight="semibold")
    note(ax, 10.0, 5.75, "our model (llm_from_scratch.model)", size=10, color=INK, weight="semibold")
    for k, (src, dst, how) in enumerate(rows):
        y = 5.3 - k * 0.45
        hot = "split" in how or "transpose" in how
        box(ax, 2.95, y, 5.4, 0.36, src, tint="gray", mono=True, fontsize=9, ha="left")
        box(ax, 10.0, y, 5.6, 0.36, dst, tint="orange" if hot else "blue", mono=True, fontsize=9, ha="left",
            color=INK2 if how == "skip" else None)
        arrow(ax, (5.68, y), (7.17, y), color=AXIS if how == "skip" else INK2, lw=1.2, ms=8)
        note(ax, 6.42, y + 0.12, how, size=8.3, color=INK)
    note(ax, 0.2, 0.18, "i = block index 0…11. Code: llm_from_scratch/gpt2_weights.py → load_weights_into_gpt(). "
                        "Check: seed 123, top_k = 50, T = 1.5 reproduces the book's 'Every effort moves you toward finding "
                        "an ideal new way to practice something!'", size=9, ha="left")
    save(fig, OUT, "ch5_weight_mapping.png")


# =============================================================================================
# Chapter 6
# =============================================================================================
@register
def ch6_classifier_head():
    fig, ax = canvas(12.6, 5.9)
    title(ax, 0.2, 5.75, "Turning GPT-2 into a spam classifier",
          sub="Freeze almost everything, replace the 50,257-way output head with a 2-way head, train the top")
    X, W = 2.3, 3.6
    stack = [
        (4.6, 0.46, "token + positional embeddings", "gray", False),
        (3.85, 0.8, "transformer blocks 1–11", "gray", False),
        (3.05, 0.5, "transformer block 12", "blue", True),
        (2.4, 0.42, "final LayerNorm", "blue", True),
        (1.7, 0.56, "NEW head: Linear(768 → 2)", "orange", True),
    ]
    for y, h, t, tint, solid in stack:
        box(ax, X, y, W, h, t, tint=tint, solid=solid, fontsize=10, color=INK2 if tint == "gray" else None)
    for y1, y2 in [(4.37, 4.25), (3.45, 3.3), (2.8, 2.61), (2.19, 1.98)]:
        arrow(ax, (X, y1), (X, y2), ms=8)
    note(ax, X, 1.05, "logits of the LAST token: [not spam, spam]", size=10, color=INK)
    box(ax, 0.55, 0.55, 0.3, 0.22, tint="gray")
    note(ax, 0.8, 0.55, "frozen (requires_grad = False)", size=9.2, ha="left")
    box(ax, 3.3, 0.55, 0.3, 0.22, tint="blue", solid=True)
    note(ax, 3.55, 0.55, "trained", size=9.2, ha="left")
    note(ax, 0.3, 0.17, "Trained: 7,090,946 of 124,441,346 parameters (5.7%) · 5 epochs · AdamW lr 5e-5",
         size=9.2, ha="left")
    # why the last token
    words = ["Do", "you", "have", "time"]
    x0, y0, c = 7.2, 4.15, 0.62
    ax.text(5.9, 5.0, "Why read only the last token?", fontsize=11.5, weight="semibold", color=INK, va="center")
    for j, w in enumerate(words):
        note(ax, x0 + j * c + c / 2, y0 + 0.42, w, size=9)
        note(ax, x0 - 0.1, y0 - j * c, w, size=9, ha="right")
        for i in range(4):
            seen = i <= j
            last = j == 3
            fc = (ORANGE if last else "#9dc8f7") if seen else "#f3f3f3"
            ax.add_patch(plt.Rectangle((x0 + i * c, y0 - j * c - (c - 0.05) / 2), c - 0.05, c - 0.05, fc=fc, ec="none"))
    ax.text(10.0, 3.55, "Causal attention: row = token,\ncolored = tokens it has seen.\n\nOnly the LAST token has\n"
                        "seen the whole message, so\nits output summarizes it.", fontsize=9.8, color=INK, va="center")
    ax.text(5.9, 1.55, "model(input)[:, -1, :]  → shape (batch, 2)\nargmax → 0 = not spam, 1 = spam",
            fontsize=9.8, family=MONO, color=INK, va="center")
    ax.text(5.9, 0.75, "Messages are padded with <|endoftext|> to 120 tokens, so the last position is\n"
                       "often a pad token. It still works (it attends to the whole message);\n"
                       "reading the last real token is a common refinement.", fontsize=9.2, color=INK2, va="center")
    save(fig, OUT, "ch6_classifier_head.png")


# =============================================================================================
# Chapter 7
# =============================================================================================
@register
def ch7_prompt_formats():
    import tiktoken
    from llm_from_scratch.instruct import (format_input, format_input_phi3, format_response, format_response_phi3,
                                           load_instruction_data)
    entry = load_instruction_data()[50]
    tok = tiktoken.get_encoding("gpt2")
    alpaca = format_input(entry) + format_response(entry)
    phi3 = format_input_phi3(entry) + format_response_phi3(entry)
    wrap = lambda s: "\n".join(textwrap.fill(line, 46) if line else "" for line in s.split("\n"))  # noqa: E731
    fig, ax = canvas(12.4, 5.4)
    title(ax, 0.2, 5.25, "Two prompt templates for the same training example",
          sub="The model learns whatever format it is fine-tuned on; at inference time you must use the same one")
    for x, name, text in [(0.25, f"Alpaca style (the book's default) · {len(tok.encode(alpaca))} tokens", alpaca),
                          (6.35, f"Phi-3 style (exercise 7.1) · {len(tok.encode(phi3))} tokens", phi3)]:
        box(ax, x + 2.9, 2.3, 5.8, 3.65, tint="gray", fc="#fafafa", lw=1.0, radius=0.1)
        ax.text(x + 0.15, 3.92, name, fontsize=10.5, weight="semibold", color=INK, va="center")
        ax.text(x + 0.15, 3.65, wrap(text), fontsize=9.3, family=MONO, color=INK, va="top", linespacing=1.35)
    note(ax, 0.25, 0.22, "During training the whole text (prompt + response + <|endoftext|>) is the input; the target is the "
                         "same text shifted by one token.", size=9.5, ha="left")
    save(fig, OUT, "ch7_prompt_formats.png")


@register
def ch7_collate():
    from llm_from_scratch.instruct import custom_collate_fn
    batch = ([0, 1, 2, 3, 4], [5, 6], [7, 8, 9])
    inputs, targets = custom_collate_fn(batch)
    fig, ax = canvas(12.8, 4.2)
    title(ax, 0.2, 4.05, "custom_collate_fn: pad per batch, shift by one, hide the padding from the loss",
          sub="The book's 3-example batch. 50256 = <|endoftext|> (used as padding); −100 = 'ignore this position' "
              "for torch's cross_entropy")
    c = 0.66

    def grid(x0, rows, head):
        ax.text(x0, 2.95, head, fontsize=10.5, weight="semibold", color=INK, va="center")
        for r, row in enumerate(rows):
            for k, v in enumerate(row):
                tint = "gray" if v == 50256 else ("orange" if v == -100 else "blue")
                box(ax, x0 + k * c + c / 2, 2.45 - r * 0.5, c - 0.05, 0.42, str(v) if v != -100 else "−100",
                    tint=tint, mono=True, fontsize=8.8, radius=0.05)

    grid(0.25, batch, "① raw token lists")
    arrow(ax, (3.75, 1.95), (4.1, 1.95))
    grid(4.25, inputs.tolist(), "② inputs: + <|endoftext|>, padded")
    arrow(ax, (7.75, 1.95), (8.1, 1.95))
    grid(8.25, targets.tolist(), "③ targets: shifted, extra pads → −100")
    note(ax, 0.25, 0.6, "Why keep ONE 50256 in the targets? So the model learns to emit <|endoftext|> when its answer is "
                        "done. Why −100 for the rest? So padding never counts in the loss.", size=9.6, ha="left", color=INK)
    note(ax, 0.25, 0.25, "Padding to the longest sequence in each batch (not the whole dataset) wastes less compute.",
         size=9.5, ha="left")
    save(fig, OUT, "ch7_collate.png")


# =============================================================================================
# Appendices
# =============================================================================================
@register
def appA_computation_graph():
    import torch.nn.functional as F
    y, x1 = torch.tensor([1.0]), torch.tensor([1.1])
    w1, b = torch.tensor([2.2], requires_grad=True), torch.tensor([0.0], requires_grad=True)
    z = x1 * w1 + b
    a = torch.sigmoid(z)
    loss = F.binary_cross_entropy(a, y)
    loss.backward()
    fig, ax = canvas(12.6, 3.9)
    title(ax, 0.2, 3.75, "A computation graph: forward pass left → right, gradients right → left",
          sub="Appendix A's one-neuron logistic regression. PyTorch records every operation, then loss.backward() "
              "applies the chain rule.")
    nodes = [(0.9, 2.55, "x₁ = 1.1", "gray"), (0.9, 1.65, "w₁ = 2.2", "blue"), (2.6, 2.1, "×", "gray"),
             (3.9, 1.3, "b = 0.0", "blue"), (4.3, 2.1, "+", "gray"), (5.95, 2.1, f"z = {z.item():.2f}", "gray"),
             (7.55, 2.1, "σ (sigmoid)", "gray"), (9.15, 2.1, f"a = {a.item():.4f}", "gray"),
             (10.95, 2.1, f"loss = {loss.item():.4f}\nBCE(a, y = 1)", "orange")]
    for x, y_, t, tint in nodes:
        w = 0.55 if t in "×+" else (1.65 if "loss" in t else 1.25)
        box(ax, x, y_, w, 0.5 if "loss" not in t else 0.7, t, tint=tint, fontsize=10, mono=True)
    for s, e in [((1.53, 2.5), (2.32, 2.18)), ((1.53, 1.7), (2.32, 2.02)), ((2.88, 2.1), (4.02, 2.1)),
                 ((3.95, 1.55), (4.15, 1.85)), ((4.58, 2.1), (5.32, 2.1)), ((6.58, 2.1), (6.92, 2.1)),
                 ((8.18, 2.1), (8.52, 2.1)), ((9.78, 2.1), (10.12, 2.1))]:
        arrow(ax, s, e)
    arrow(ax, (10.3, 1.5), (1.4, 1.3), color=ORANGE, ls=(0, (5, 3)), rad=-0.12)
    note(ax, 0.3, 0.45, f"∂loss/∂w₁ = (a − y)·x₁ = {w1.grad.item():.4f}      ∂loss/∂b = a − y = {b.grad.item():.4f}"
                        "      → the optimizer moves w₁ and b a little in the opposite direction",
         size=10, ha="left", color=INK)
    save(fig, OUT, "appA_computation_graph.png")


@register
def appA_training_loop():
    import math
    fig, ax = canvas(9.0, 6.0)
    title(ax, 0.2, 5.85, "The PyTorch training loop: five lines, repeated", sub="Appendix A · the same skeleton is used in chapters 5, 6 and 7")
    steps = ["① forward\nlogits = model(x)", "② loss\nF.cross_entropy(logits, y)", "③ reset gradients\noptimizer.zero_grad()",
             "④ backpropagate\nloss.backward()", "⑤ update weights\noptimizer.step()"]
    cx, cy, R = 4.5, 2.55, 2.2
    pts = []
    for k, t in enumerate(steps):
        ang = math.radians(90 - k * 72)
        x, y = cx + R * math.cos(ang), cy + R * math.sin(ang)
        pts.append((x, y))
        box(ax, x, y, 2.4, 0.78, t, tint="orange" if k == 3 else "blue", mono=True, fontsize=8.8)
    for k in range(5):
        (x1, y1), (x2, y2) = pts[k], pts[(k + 1) % 5]
        dx, dy = x2 - x1, y2 - y1
        d = math.hypot(dx, dy)
        arrow(ax, (x1 + dx / d * 0.75, y1 + dy / d * 0.55), (x2 - dx / d * 0.75, y2 - dy / d * 0.55), rad=-0.15)
    note(ax, cx, cy + 0.15, "for epoch in range(num_epochs):\n    for x, y in train_loader:", size=9.5, family=MONO, color=INK)
    note(ax, cx, cy - 0.45, "(once per batch)", size=9)
    note(ax, 0.25, 0.12, "model.train() during training (dropout on) · model.eval() + torch.no_grad() to evaluate",
         size=9.3, ha="left")
    save(fig, OUT, "appA_training_loop.png")


@register
def appD_lr_schedule():
    from llm_from_scratch.train_extras import lr_at_step
    total, warmup = 9 * 15, int(0.2 * 9 * 15)
    lrs = [lr_at_step(s, total, warmup, 1e-3, initial_lr=1e-5, min_lr=1e-5) for s in range(total)]
    fig = plt.figure(figsize=(9.5, 4.3))
    ax = fig.add_axes([0.09, 0.13, 0.87, 0.62])
    ax.plot(range(total), lrs, color=BLUE)
    ax.axvline(warmup, color=INK2, lw=1.2, ls=(0, (6, 4)))
    ax.text(warmup + 1.5, 0.00104, f"warmup ends · step {warmup}", fontsize=9.5, color=INK, va="bottom")
    ax.text(5, 0.0006, "linear\nwarmup", fontsize=10, color=INK)
    ax.text(70, 0.00068, "cosine decay +\ngradient clipping", fontsize=10, color=INK)
    ax.set_xlim(0, total)
    ax.set_ylim(0, 0.00115)
    ax.set_yticks([0, 0.00025, 0.0005, 0.00075, 0.001], ["0", "0.00025", "0.0005", "0.00075", "0.001"])
    ax.set_xlabel("training step (15 epochs × 9 batches)")
    ax.set_ylabel("learning rate")
    fig.text(0.015, 0.98, "Appendix D's learning-rate schedule: warm up, then glide down", fontsize=13,
             weight="semibold", color=INK, va="top")
    fig.text(0.015, 0.905, "Start 1e-5 → peak 0.001 (AdamW's default lr: the book's peak_lr = 5e-4 is never passed to the "
                           "optimizer) → cosine down to 1e-5.", fontsize=10, color=INK2, va="top")
    save(fig, OUT, "appD_lr_schedule.png")


@register
def appD_grad_clipping():
    fig = plt.figure(figsize=(6.6, 5.0))
    ax = fig.add_axes([0.1, 0.1, 0.62, 0.66])
    g = torch.tensor([3.0, 4.0])
    gc = g / g.norm()
    ax.add_patch(plt.Circle((0, 0), 1.0, fc="none", ec=INK2, lw=1.2, ls=(0, (6, 4))))
    ax.annotate("", xy=g.tolist(), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2, mutation_scale=16))
    ax.annotate("", xy=gc.tolist(), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4, mutation_scale=16))
    ax.text(3.05, 4.05, "gradient g\n‖g‖ = 5", fontsize=10, color=INK, va="bottom")
    ax.text(0.65, 0.55, "clipped: g · 1/‖g‖\n‖g‖ = 1", fontsize=10, color=INK, ha="left", va="bottom")
    ax.text(0.72, -0.78, "max_norm = 1", fontsize=9.5, color=INK)
    ax.set_xlim(-1.3, 4.8)
    ax.set_ylim(-1.3, 4.8)
    ax.set_aspect("equal")
    ax.axhline(0, color=AXIS, lw=1)
    ax.axvline(0, color=AXIS, lw=1)
    ax.plot([], [], color=ORANGE, label="before clipping")
    ax.plot([], [], color=BLUE, label="after clipping")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.text(0.015, 0.98, "Gradient clipping: same direction, capped length", fontsize=13, weight="semibold", color=INK, va="top")
    fig.text(0.015, 0.915, "clip_grad_norm_(params, max_norm=1.0): if ‖g‖ > 1 then g ← g / ‖g‖.\nThe book's example "
                           "G = [[1, 2], [2, 4]] has ‖G‖ = 5, so it becomes G / 5.", fontsize=10, color=INK2, va="top")
    save(fig, OUT, "appD_grad_clipping.png")


@register
def appE_lora():
    fig, ax = canvas(13.0, 5.2)
    title(ax, 0.2, 5.05, "LoRA: freeze W, learn a thin low-rank update A·B beside it",
          sub="output = x·W + α·(x·A·B). B starts at zero, so training starts from exactly the pretrained model.")
    box(ax, 0.8, 2.5, 0.9, 0.6, "x\n(…, 768)", tint="gray", mono=True, fontsize=9)
    box(ax, 3.1, 3.55, 1.6, 1.6, "W\n768 × 768\nfrozen\n589,824", tint="gray", fontsize=9.5, color=INK2)
    box(ax, 2.5, 1.2, 0.36, 1.5, "", tint="blue", solid=True)
    note(ax, 2.5, 0.25, "A: 768 × 16", size=9, color=INK)
    box(ax, 3.75, 1.2, 1.5, 0.36, "", tint="blue", solid=True)
    note(ax, 3.75, 1.62, "B: 16 × 768 (starts at 0)", size=9, color=INK)
    ax.add_patch(plt.Circle((5.15, 1.2), 0.24, fc="#ffffff", ec=INK2, lw=1.1))
    note(ax, 5.15, 1.2, "×α", size=9.5, color=INK)
    ax.add_patch(plt.Circle((5.9, 2.5), 0.2, fc="#ffffff", ec=INK2, lw=1.1))
    note(ax, 5.9, 2.5, "+", size=13, color=INK)
    box(ax, 7.05, 2.5, 1.55, 0.6, "output\n(…, 768)", tint="gray", mono=True, fontsize=9)
    for s, e in [((1.25, 2.6), (2.3, 3.4)), ((1.25, 2.4), (2.32, 1.5)), ((2.68, 1.2), (3.0, 1.2)), ((4.5, 1.2), (4.91, 1.2)),
                 ((5.3, 1.38), (5.78, 2.33)), ((3.9, 3.4), (5.72, 2.6)), ((6.1, 2.5), (6.27, 2.5))]:
        arrow(ax, s, e, ms=9)
    note(ax, 6.0, 0.65, "trainable per matrix: 768·16 + 16·768\n= 24,576 (4.2% of W)", size=9.3, color=INK, ha="left")
    a2 = fig.add_axes([0.745, 0.12, 0.2, 0.5])
    hbars(a2, [124_441_346, 7_090_946, 2_666_528], ["all weights", "chapter 6:\nlast block + head", "appendix E:\nLoRA r = 16"],
          fmt="{:,.0f}")
    a2.set_xticks([])
    a2.grid(False)
    a2.spines["bottom"].set_visible(False)
    a2.set_title("Trainable parameters,\nGPT-2 spam classifier", fontsize=10.5)
    fig.text(0.62, 0.03, "Book's test accuracy: 95.67% (chapter 6), 98.00% (LoRA).", fontsize=9, color=INK2)
    save(fig, OUT, "appE_lora.png")
