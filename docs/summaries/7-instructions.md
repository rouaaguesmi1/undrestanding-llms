# Chapter 7 · Fine-tuning to follow instructions

> **In one sentence:** To turn the pretrained GPT-2 into a small assistant, train it on 1,100 instruction–response pairs written in a fixed prompt template, batched with a collate function that pads, shifts and masks, then let a larger LLM grade its answers.

| Before | This chapter | Next |
|---|---|---|
| [Chapter 6](6-classification.md) fine-tuned GPT-2 to output one of two labels. | Prompt templates, a custom collate function, fine-tuning GPT-2 medium, saving the answers, and judging them with Llama 3. | [Appendix D](D-training-loop.md) improves the training loop; [appendix E](E-lora.md) fine-tunes with a fraction of the weights. |

## The story of the chapter

### 7.1 · Introduction to instruction fine-tuning

A pretrained model completes text. Ask it a question and it may continue with more questions. **Instruction fine-tuning**, also called supervised fine-tuning, trains it on examples of requests paired with good answers, until answering becomes its natural continuation. This is the step that makes a chat assistant out of a base model.

### 7.2 · Preparing a dataset for supervised instruction fine-tuning

The dataset holds **1,100 entries** in a JSON file. Each entry has three parts:
- an **instruction**, such as "What is an antonym of 'complicated'?";
- an optional **input** that the instruction works on;
- the desired **output**: "An antonym of 'complicated' is 'simple'."

`format_input` writes every entry into the same **prompt template**, in the Alpaca style:
1. an opening sentence describing the task;
2. a `### Instruction:` section;
3. a `### Input:` section, left out when the entry has no input;
4. a `### Response:` section, which the answer follows.

The chapter also shows the shorter **Phi-3** style, which uses `<|user|>` and `<|assistant|>` markers instead. The template itself matters less than using the same one in training and later in use.

The data is split into 85% for training, 10% for testing and 5% for validation: 935, 110 and 55 entries.

![Two prompt templates for the same training example](../../figures/ch7_prompt_formats.png)

*The same entry written in the Alpaca template (left) and the shorter Phi-3 template (right). The model learns whichever one it is trained on.*

<!-- viz: template -->

### 7.3 · Organizing data into training batches

Instruction examples vary a lot in length, so batching needs a custom **collate function**, the step that turns a list of examples into one batch tensor. `custom_collate_fn` does five things:
1. **Tokenize** every formatted example; `InstructionDataset` does this once, in advance.
2. **Pad** each example to the longest one *in its batch*, not the longest in the whole dataset, so most batches stay short. The padding token is end-of-text, 50256, and every example first gets one extra 50256 of its own.
3. **Shift** by one to make the targets, exactly as in pretraining.
4. **Mask** the padding in the targets. Every padding position except the first becomes **−100**, the value PyTorch's `cross_entropy` ignores by default. The first one stays, so the model learns to end its answer with an end-of-text token instead of rambling on.
5. **Truncate** to a maximum length (1,024, the model's context) if an example is too long.

An optional extra, explored in exercise 7.2, also masks the instruction tokens, so the loss covers only the response.

![custom_collate_fn: pad per batch, shift by one, hide the padding from the loss](../../figures/ch7_collate.png)

*Three examples of different lengths become one rectangular batch. Targets are the inputs shifted by one, and the padding beyond the first end-of-text is replaced by −100.*

### 7.4 · Creating data loaders for an instruction dataset

The data loaders take the collate function through `functools.partial`, which fixes its device and maximum length in advance. Batches of 8 have different lengths, for example (8, 61) for one and longer for another, because each batch is only as long as its longest example. Moving the tensors to the GPU inside the collate function lets the loading run in the background while the model trains.

### 7.5 · Loading a pretrained LLM

GPT-2 small is too limited to follow instructions well, so the book loads **GPT-2 medium** (355 million parameters) with OpenAI's weights. Asked to "Convert the active sentence to passive: 'The chef cooks the meal every day.'", the untuned model writes a response section but just repeats the sentence and part of the instruction.

### 7.6 · Fine-tuning the LLM on instruction data

Training reuses chapter 5's `train_model_simple` unchanged: same loss, same loop. The settings are AdamW with a learning rate of 0.00005 and a weight decay of 0.1, for 2 epochs. Every weight trains.

The losses start at 3.8259 (training) and 3.7619 (validation) and fall to **0.300 and 0.657** by the last step. The run takes 15.78 minutes on an M3 MacBook Air's CPU and under a minute on an A100 GPU. After fine-tuning, the passive-voice test comes back as "The meal is cooked every day by the chef."

![Training and validation loss during instruction fine-tuning](../../figures/result_ch7_instruction_loss.png)

*Our laptop run with GPT-2 small, the notebook's default. Most of the improvement happens in the first epoch.*

### 7.7 · Extracting and saving responses

The model answers all 110 test instructions. The code keeps only the text after `### Response:`, and stores it next to the reference answers in `instruction-data-with-response.json`. That file can be scored later without running the model again. The weights are saved as `gpt2-medium355M-sft.pth`.

### 7.8 · Evaluating the fine-tuned LLM

Judging free text is hard. The chapter lists three common approaches:
- **benchmarks with short or multiple-choice answers,** such as MMLU, which test knowledge;
- **human preference,** as in the LMSYS Chatbot Arena, where people choose between two models' answers;
- **automated judging by a stronger LLM,** as in AlpacaEval.

The book takes the third approach. **Llama 3**, an 8-billion-parameter model running locally through **Ollama**, scores each answer from 0 to 100 against the reference answer. The fine-tuned GPT-2 medium averages **50.32** over the 110 test answers.

For comparison, the same method scores Llama 3 8B at 58.51 before its own instruction tuning and 82.6 after. Better results would need:
- more or better data;
- other training settings or prompt templates;
- a larger model;
- a further step called preference tuning.

### 7.9 · Conclusions

The book has now covered the whole cycle: data preparation, attention, the architecture, pretraining, and two kinds of fine-tuning. Next steps:
- **preference fine-tuning,** for example with DPO, which nudges the model towards answers people prefer; the book's repository has a bonus chapter on it;
- **staying current,** by following new papers on arXiv.

## The chapter in one picture

```mermaid
flowchart LR
  a["1,100 instruction–response pairs"] --> b["Alpaca prompt template"] --> c["Collate: pad, shift, mask with −100"] --> d["Fine-tune GPT-2 medium, 2 epochs"] --> e["Answer the 110 test instructions"] --> f["Llama 3 judge: average 50.32"]
```

## Numbers to remember

| Number | What it is |
|---|---|
| 1,100 | entries in the instruction dataset |
| 935 · 55 · 110 | training, validation and test entries (85%, 5%, 10%) |
| 50256 | the end-of-text token, used as padding; the first one in each target is kept |
| −100 | target value that `cross_entropy` ignores |
| 355 million | parameters in GPT-2 medium, the model the book fine-tunes |
| 0.00005 and 2 | learning rate and number of epochs |
| 3.8259 → 0.300 | training loss before and after fine-tuning (validation: 3.7619 → 0.657) |
| 50.32 | average judge score from Llama 3 8B, out of 100 |

## Easy to get wrong

- **Masking every padding token.** Keep the first end-of-text in each target, or the model never learns to stop.
- **Padding to the longest example in the dataset.** Padding per batch is faster and changes nothing in the results.
- **Changing the template between training and use.** The model learned to answer after `### Response:`; a different format confuses it.
- **Trusting a single judge score.** LLM judges are useful but imperfect, and the score depends on the judge's prompt. Compare models with the same judge and prompt.
- **Expecting GPT-2 small to do well.** It is too small; the book uses medium for a reason.
- **Comparing raw generated text with the reference.** Cut the prompt off the output first, keeping only the response.

## Check yourself

<details><summary>Why does the collate function keep exactly one end-of-text token in each target?</summary>

So the model learns to produce end-of-text after its answer, which tells the generation loop when to stop. The other padding tokens are set to −100 so they do not count in the loss.

</details>

<details><summary>What does the value −100 do in the targets?</summary>

PyTorch's `cross_entropy` uses −100 as its default `ignore_index`: positions with that target add nothing to the loss and no gradient.

</details>

<details><summary>Why pad per batch instead of to the longest example in the dataset?</summary>

Most batches are then much shorter, so training is faster and wastes less memory. The masked padding does not affect the loss either way.

</details>

<details><summary>How does instruction fine-tuning differ from chapter 6's classification fine-tuning?</summary>

The model keeps its full vocabulary output and learns to write whole answers, so it can handle many tasks. Chapter 6 replaced the output with 2 classes and trained it for one task.

</details>

<details><summary>Name the three common ways to evaluate an instruction-tuned model.</summary>

Benchmarks with short or multiple-choice answers (MMLU), human preference between models' answers (LMSYS Chatbot Arena), and automated judging by a stronger LLM (AlpacaEval, or Llama 3 in this chapter).

</details>

## Go further

- **Run it:** [notebook 07_finetune_instructions](../../notebooks/07_finetune_instructions.ipynb) fine-tunes GPT-2 small by default (`LLMFS_CH7_MODEL` switches to medium), and runs the Llama 3 judge if Ollama is installed.
- **Play with it:** the collate demo in the [study site's fine-tuning section](https://rouaaguesmi1.github.io/undrestanding-llms/#finetune).
- **Build:** [preference tuning with DPO](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07/04_preference-tuning-with-dpo) (repository bonus).
- **Try:** [Ollama](https://ollama.com), to run Llama 3 on your own computer.
- **Next:** [Appendix D · Adding bells and whistles to the training loop](D-training-loop.md)
