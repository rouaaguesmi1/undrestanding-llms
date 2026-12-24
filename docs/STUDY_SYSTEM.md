# How to learn this book by heart, and actually understand it

Reading 370 pages front to back, highlighting as you go, *feels* like learning. It mostly isn't. When the
words look familiar on the second read, the familiarity is mistaken for knowledge (the *fluency illusion*).
A large review of study techniques (Dunlosky et al., 2013) rated rereading and highlighting as **low
utility**, and two techniques as **high utility**: testing yourself and spacing your practice out.

This repo is built around that finding. You will read less, and spend most of your time retrieving,
predicting, rebuilding and explaining.

## The seven moves and where they live

| Move | What you do | Why it works | Where in this repo |
|---|---|---|---|
| **Retrieve** | Answer from memory before seeing the answer | Each retrieval strengthens the memory far more than rereading (Roediger & Karpicke, 2006) | `study/quiz.py`, the 🧠 self-tests in every notebook, flashcards on the site |
| **Space** | Review just before you would forget: 1, 2, 4, 8, 16 days | Spaced practice beats massed practice for long-term retention (Cepeda et al., 2006) | Leitner boxes in `quiz.py`; drills on day 0, 3 and 10 |
| **Interleave** | Mix chapters within one session | Mixing forces you to recognize *which* idea applies, not just how (Kornell & Bjork, 2008; Rohrer & Taylor, 2007) | `quiz.py` mixes chapters by default; review days 7, 14, 20 |
| **Generate** | Predict the output before running a cell; write code from a blank page | Producing an answer beats reading it (Slamecka & Graf, 1978), even when your first guess is wrong (Kornell, Hays & Bjork, 2009) | 🔮 Predict prompts; `study/drills/` |
| **Explain** | Say *why*, in your own words | Self-explanation builds connected understanding (Chi et al., 1994) | "why" cards; the Feynman prompts below; 🔗 Connect-the-dots sections |
| **See it** | Pair every idea with a picture | Words plus visuals are remembered better than words alone (Paivio, 1986; Mayer, 2009) | `figures/` (diagrams and GIFs), the interactive site |
| **Break it** | Run broken code and diagnose the symptom | Effortful, error-full practice is a *desirable difficulty* (Bjork, 1994) | 🐛 Bug zoo in every notebook; "bug" cards |

## The daily loop (60–90 minutes)

1. **Warm up: retrieve (10 min).** `python study/quiz.py`. Due cards first, mixed chapters. Grade yourself
   honestly; a "no" is information, not failure.
2. **Learn: one notebook section (30–40 min).** Read the TL;DR, look at the figure, then *predict* before
   every 🔮 cell. Write the prediction down. Run, compare, and note the surprise. On the first day of a
   chapter, read its [summary](summaries/) first (10 min) so you know where the chapter is going.
3. **Generate: build or explain (15–20 min).** Do the chapter's drill, or explain today's idea out loud in
   five sentences without notes (the Feynman prompt below).
4. **Connect (5 min).** One sentence linking today's idea to an earlier chapter. "Causal masking (3) is why
   the classifier (6) reads the last token."

When stuck for more than 15 minutes: `python study/search.py <words>` or `--explain <concept>`, the
[glossary](GLOSSARY.md), or the links in [RESOURCES.md](RESOURCES.md). Struggle first, then look: the
struggle is what makes the answer stick.

## The 21-day plan

About an hour a day. Notebook numbers refer to [`notebooks/`](../notebooks); "§" to their sections.

| Day | Learn | Generate | Retrieve |
|---|---|---|---|
| 1 | 00 PyTorch primer (all) | Exercises A.1–A.3 | `quiz.py --chapter A --new 15` |
| 2 | 01 Understanding LLMs, bigram mini project | Feynman: "what is an LLM?" | `quiz.py --new 10` |
| 3 | 02 §1–5: tokens, IDs, BPE | Play with BPE on the site | `quiz.py` |
| 4 | 02 §6–8: sliding window, embeddings | **Drill 02** | `quiz.py` |
| 5 | 03 §1–3: attention, Q/K/V, √d_k | 60-second sketch of attention | `quiz.py` |
| 6 | 03 §4–5: causal mask, multi-head | **Drill 03** | `quiz.py` |
| 7 | **Review**: skim TL;DRs of 00–03 | Redo drill 02 from scratch | `quiz.py --cram 30 --chapter A 1 2 3` |
| 8 | 04 §1–4: layer norm, GELU, feed-forward, shortcuts | Shape detective with [SHAPES.md](SHAPES.md) | `quiz.py` |
| 9 | 04 §5–7: block, full model, generation | 60-second sketch of the whole GPT | `quiz.py` |
| 10 | (none) | **Drill 04**; redo drill 03 (day 3 for it) | `quiz.py` |
| 11 | 05 §1–4: loss, perplexity, training loop | Predict the loss curve before training | `quiz.py` |
| 12 | 05 §5–7: decoding, saving, GPT-2 weights | **Drill 05** | `quiz.py` |
| 13 | 08 Appendix D: warmup, cosine, clipping | **Drill D** | `quiz.py` |
| 14 | **Review** | Redo drill 04; a chapter-in-a-tweet for chapters 1–5 | `quiz.py --cram 40` |
| 15 | 06 §1–5: data, loaders, new head | Feynman: "why the last token?" | `quiz.py` |
| 16 | 06 §6–9: train, evaluate, use | **Drill 06** | `quiz.py` |
| 17 | 09 Appendix E: LoRA | **Drill E**; redo drill 03 (day 10 for it) | `quiz.py` |
| 18 | 07 §1–4: instruction data, collate | **Drill 07** | `quiz.py` |
| 19 | 07 §5–8: fine-tune, read answers, judge | Write 3 instructions of your own and test them | `quiz.py` |
| 20 | **Review**: read [PAPER.md](PAPER.md) | Redo drills 05 and 07, timed | `quiz.py --cram 50` |
| 21 | **Capstone** | Rebuild the GPT from a blank file (drills 03 + 04 + 05 in one sitting), load GPT-2's weights into *your* model, generate text. Then teach the whole book in 10 minutes, recorded. | `quiz.py --stats` |

Shorter on time? Do two rows a day (an 11-day sprint) but keep the review days. After day 21, keep
`quiz.py` at 10 minutes a day; within a few weeks most cards reach box 5 and come back once a fortnight.

## Six study games

These make the moves above fun. Each takes 5–15 minutes.

1. **The 60-second GPT.** Blank page, timer on, draw the full architecture from token IDs to logits, with the
   shapes. Compare with [`figures/gpt_architecture.png`](../figures/gpt_architecture.png). Repeat on later
   days until it is perfect.
2. **Shape detective.** Cover the shape column of [SHAPES.md](SHAPES.md) and fill it in. Then do it for a
   different model size (GPT-2 medium: 1024 dims, 16 heads, 24 layers).
3. **Bug safari.** In each notebook's 🐛 bug zoo, predict the exact error message or symptom *before*
   running. Keep score.
4. **Number anchors.** Eight numbers unlock most of the book. Learn their stories, not the digits:
   - **50,257**: GPT-2's vocabulary. 256 byte tokens + 50,000 merges + `<|endoftext|>`.
   - **768**: the width of every token vector in GPT-2 small = 12 heads × **64**.
   - **12 / 12**: heads and layers of GPT-2 small.
   - **1,024**: the context length, the rows of the positional embedding table.
   - **3,072**: the feed-forward hidden size = 4 × 768.
   - **163M → 124M**: the book's count minus the 38.6M of the tied output head.
   - **10.8**: ln(50,257), the loss of pure guessing. Any untrained GPT starts here.
5. **Chapter in a tweet.** Summarize a chapter in 280 characters, then compare with
   [BOOK_IN_ONE_PAGE.md](BOOK_IN_ONE_PAGE.md). What did you leave out, and did it matter?
6. **The rebuild race.** Time yourself on a drill. Beat your previous time three days later.

**Optional memory palace for the forward pass.** Mnemonics are not great for *understanding* (Dunlosky et
al. rate them low), but they are good for remembering an order. Walk through your home: the front door
*splits words* (tokenizer); the hallway hands each word a *name badge and a seat number* (token and
positional embeddings); then twelve identical rooms, each with a *mirror* (layer norm), a *meeting table*
where everyone may only look at people who arrived earlier (masked attention), a *corridor back to the door
of the room* (shortcut), a second mirror and a *gym* that stretches you 4× and back (feed-forward), and
another corridor; a last mirror (final norm); and a window with 50,257 panes, one per word (output head).

## Feynman prompts

Explain each to an imaginary 12-year-old, out loud, in under two minutes. Wherever you stall or reach for
jargon, that is the gap to revisit.

1. Why can an LLM do things it was never trained to do? (ch. 1)
2. Why does the tokenizer never meet a word it does not know? (ch. 2)
3. What is attention, using a classroom where students may only listen to classmates who spoke before them? (ch. 3)
4. Why does adding the input back (a shortcut) help a deep network learn? (ch. 4)
5. What does a loss of 10.8 mean, and why does every untrained GPT start there? (ch. 5)
6. Why does the spam classifier read only the last token? (ch. 6)
7. Why are most padding tokens replaced with −100, but not the first one? (ch. 7)
8. Why start training with tiny steps? (appendix D)
9. How can 2% of the parameters do the work of all of them? (appendix E)

## Am I done? A self-assessment ladder

For each chapter, climb as far as you can:

1. **Recognize**: the quiz cards for the chapter are in box 3 or higher (`quiz.py --stats`).
2. **Explain**: you can answer its Feynman prompt without stalling.
3. **Implement**: its drill passes from a blank file, without looking anything up.
4. **Extend**: you can do one of the notebook's 🏋️ exercises you have not seen before, or answer "what
   would change if...?" (a different model size, no mask, rank 4 instead of 16).

Level 3 on chapters 2–5 means you can write a GPT from scratch. Level 4 means you are ready for the next
book, *Build a Reasoning Model (From Scratch)*.

## References

- Bjork, R. A. (1994). Memory and metamemory considerations in the training of human beings. In J. Metcalfe &
  A. Shimamura (Eds.), *Metacognition: Knowing about knowing* (pp. 185–205). MIT Press.
- Brown, P. C., Roediger, H. L., & McDaniel, M. A. (2014). *Make It Stick: The Science of Successful
  Learning*. Harvard University Press.
- Cepeda, N. J., Pashler, H., Vul, E., Wixted, J. T., & Rohrer, D. (2006). Distributed practice in verbal
  recall tasks: A review and quantitative synthesis. *Psychological Bulletin, 132*(3), 354–380.
- Chi, M. T. H., de Leeuw, N., Chiu, M.-H., & LaVancher, C. (1994). Eliciting self-explanations improves
  understanding. *Cognitive Science, 18*(3), 439–477.
- Dunlosky, J., Rawson, K. A., Marsh, E. J., Nathan, M. J., & Willingham, D. T. (2013). Improving students'
  learning with effective learning techniques. *Psychological Science in the Public Interest, 14*(1), 4–58.
- Kornell, N., & Bjork, R. A. (2008). Learning concepts and categories: Is spacing the "enemy of induction"?
  *Psychological Science, 19*(6), 585–592.
- Kornell, N., Hays, M. J., & Bjork, R. A. (2009). Unsuccessful retrieval attempts enhance subsequent
  learning. *Journal of Experimental Psychology: Learning, Memory, and Cognition, 35*(4), 989–998.
- Leitner, S. (1972). *So lernt man lernen*. Herder.
- Mayer, R. E. (2009). *Multimedia Learning* (2nd ed.). Cambridge University Press.
- Paivio, A. (1986). *Mental Representations: A Dual Coding Approach*. Oxford University Press.
- Roediger, H. L., & Karpicke, J. D. (2006). Test-enhanced learning: Taking memory tests improves long-term
  retention. *Psychological Science, 17*(3), 249–255.
- Rohrer, D., & Taylor, K. (2007). The shuffling of mathematics problems improves learning. *Instructional
  Science, 35*(6), 481–498.
- Slamecka, N. J., & Graf, P. (1978). The generation effect: Delineation of a phenomenon. *Journal of
  Experimental Psychology: Human Learning and Memory, 4*(6), 592–604.
