# Rebuild-from-memory drills

Reading code feels like understanding. Writing it from a blank page shows whether you do. Each file here is a
skeleton: docstrings, shapes and hints, with the body replaced by `raise NotImplementedError`. Fill it in
**without looking at `llm_from_scratch/` or the notebooks**, then let the tests judge.

| Drill | You rebuild | Chapter | Run |
|---|---|---|---|
| [drill_02_text.py](drill_02_text.py) | `SimpleTokenizerV2`, the sliding-window `GPTDatasetV1`, input embeddings | 2 | `pytest study/drills -k text` |
| [drill_03_attention.py](drill_03_attention.py) | simple attention, `CausalAttention`, `MultiHeadAttention` | 3 | `pytest study/drills -k attention` |
| [drill_04_gpt.py](drill_04_gpt.py) | `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock`, `GPTModel` | 4 | `pytest study/drills -k gpt` |
| [drill_05_training.py](drill_05_training.py) | the loss, perplexity, `generate` with temperature and top-k | 5 | `pytest study/drills -k training` |
| [drill_06_classify.py](drill_06_classify.py) | the classification head and freezing, `classify` | 6 | `pytest study/drills -k classify` |
| [drill_07_instruct.py](drill_07_instruct.py) | the Alpaca prompt, `custom_collate_fn` | 7 | `pytest study/drills -k instruct` |
| [drill_D_schedule.py](drill_D_schedule.py) | warmup + cosine schedule, your own gradient clipping | D | `pytest study/drills -k schedule` |
| [drill_E_lora.py](drill_E_lora.py) | `LoRALayer`, `LinearWithLoRA`, `replace_linear_with_lora` | E | `pytest study/drills -k lora` |

Untouched drills are reported as **skipped**; a wrong implementation **fails** with a hint about what differs.

## The method

1. **Day 0**, right after the chapter: attempt the drill. Allow yourself `python study/search.py <concept>`
   when stuck. That tool explains the idea without giving you the code.
2. When the tests pass, compare your code with the reference. Note one difference in style or idea.
3. **Day 3**: reset the file (`git checkout study/drills/drill_03_attention.py`) and do it again, faster.
4. **Day 10**: once more. If you can write `MultiHeadAttention` from scratch in under 10 minutes, it is yours.

Spacing the attempts out (day 0, 3, 10) beats doing it three times in a row: each retrieval after a gap
strengthens memory more. See [docs/STUDY_SYSTEM.md](../../docs/STUDY_SYSTEM.md).

## Checking the checks

`DRILLS_REFERENCE=1 pytest study/drills` runs every test against the repo's reference implementation. All
must pass; that is how the tests themselves are verified.
