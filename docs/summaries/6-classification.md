# Chapter 6 · Fine-tuning for classification

> **In one sentence:** To turn the pretrained GPT-2 into a spam detector, swap its 50,257-word output layer for a 2-class one, train only the top of the network on labelled messages, and read the prediction from the last token, the only one that has seen the whole message.

| Before | This chapter | Next |
|---|---|---|
| [Chapter 5](5-pretraining.md) loaded OpenAI's pretrained GPT-2, which writes fluent English. | Prepare a labelled dataset, replace the output layer, choose what to train, measure loss and accuracy, fine-tune, and classify new messages. | [Chapter 7](7-instructions.md) fine-tunes the same model to follow instructions instead. |

## The story of the chapter

### 6.1 · Different categories of fine-tuning

There are two ways to fine-tune:
- **Instruction fine-tuning** teaches a model to follow requests in plain language. It can then handle many tasks, but needs larger and more varied data (chapter 7).
- **Classification fine-tuning** teaches it to pick one label from a fixed list, such as "spam" or "not spam". The model becomes a specialist that can do nothing else, but it needs less data and less computing.

This chapter does classification.

### 6.2 · Preparing the dataset

The data is the SMS Spam Collection: 4,825 normal messages ("ham") and 747 spam. With so many more normal messages, a model could score well by always answering "not spam".

The book therefore **undersamples**: it keeps 747 random ham messages to match the 747 spam, which gives 1,494 messages and a balanced task. The labels become numbers (ham 0, spam 1), and the messages are split at random:
- 70% for training: 1,045 messages;
- 10% for validation: 149;
- 20% for testing: 300.

### 6.3 · Creating data loaders

Messages have different lengths, but a batch must be a rectangle of numbers. `SpamDataset` pads every message with the end-of-text token, 50256, up to the length of the longest training message, **120 tokens**. The validation and test sets are padded, or cut, to the same 120.

With 8 messages per batch, this makes 130 training batches, 19 validation batches and 38 test batches. Each batch is an (8, 120) tensor of token IDs plus 8 labels.

### 6.4 · Initializing a model with pretrained weights

The chapter loads GPT-2 small with OpenAI's weights, exactly as in chapter 5, and checks that it still writes good text. Then it asks the model whether a message is spam, "Answer with 'yes' or 'no'". The answer is not "yes" or "no": a pretrained model continues text, it does not follow instructions. A dedicated classification layer is the direct fix.

### 6.5 · Adding a classification head

The output head is replaced: instead of a layer from 768 numbers to 50,257 word scores, a new layer maps 768 numbers to **2 class scores**. Then the chapter chooses what to train:
1. **freeze** every weight (`requires_grad = False`);
2. **unfreeze** the last transformer block and the final layer norm;
3. the new head is trainable from the start, because it is new.

That makes about 7.1 million trainable weights, 5.7% of the model. Training only the top is faster, and the lower layers already capture general language well. The book found that training a little more than the head alone gives better results.

The model still outputs one row per token: "Do you have time" gives a (1, 4, 2) tensor. Only the **last token's row** is used. Because of the causal mask, the last token is the only one that has attended to every token of the message, so its vector summarises the whole message.

![Turning GPT-2 into a spam classifier](../../figures/ch6_classifier_head.png)

*The 50,257-word head is swapped for a 2-class head. Only the last block, the final norm and the new head train, and the prediction is read from the last token.*

<!-- viz: lasttoken -->

### 6.6 · Calculating the classification loss and accuracy

The predicted class is the larger of the last token's two scores (`argmax`); softmax is not needed to choose. Before fine-tuning, the accuracies are about 46.25% (training), 45.00% (validation) and 48.75% (test). That is a coin toss: the new head is random.

Accuracy cannot be trained directly, because it has no useful gradient. The loss is therefore the cross-entropy between the last token's two scores and the true label: chapter 5's loss, over 2 classes instead of 50,257.

### 6.7 · Fine-tuning the model on supervised data

`train_classifier_simple` is chapter 5's loop, with two changes:
- it counts the examples seen rather than the tokens;
- it measures accuracy after each epoch.

The settings are AdamW with a learning rate of 5e-5 and a weight decay of 0.1, for 5 epochs. The run takes 5.65 minutes on an M3 MacBook Air.

Final accuracies: **97.21% training, 97.32% validation, 95.67% test**. The training and validation losses fall together, so the model is not just memorising. The small gap to the test score is normal.

![Classification loss and accuracy during fine-tuning](../../figures/result_ch6_classifier.png)

*Our laptop run, which ends with exactly the book's accuracies. Loss falls steadily, and accuracy climbs from coin-toss level to about 97% within five epochs.*

### 6.8 · Using the LLM as a spam classifier

`classify_review` wraps the steps for a new message:
1. tokenize it;
2. cut it to 120 tokens and pad it;
3. run the model and take the last token's scores;
4. answer "spam" or "not spam".

The test messages:
- "You are a winner you have been specially selected to receive 1000 dollars cash..." is classified as spam;
- "Hey, just wanted to check if we're still on for dinner tonight? Let me know!" is classified as not spam.

The fine-tuned weights are saved with `torch.save` as `review_classifier.pth`.

## The chapter in one picture

```mermaid
flowchart LR
  a["Balanced, labelled messages"] --> b["Pad to 120 tokens"] --> c["Pretrained GPT-2"] --> d["New 2-class head, top layers trainable"] --> e["Last token's scores"] --> f["spam or not spam"]
```

## Numbers to remember

| Number | What it is |
|---|---|
| 4,825 and 747 | normal and spam messages in the raw dataset |
| 1,494 | messages after balancing: 1,045 train, 149 validation, 300 test |
| 120 | tokens per message after padding |
| 130 · 19 · 38 | training, validation and test batches of 8 |
| 768 → 2 | the new classification head |
| about 46% | accuracy before fine-tuning: a coin toss |
| 5e-5, 5 epochs | learning rate and length of fine-tuning |
| 97.21 · 97.32 · 95.67% | final training, validation and test accuracy |

## Easy to get wrong

- **Reading the first token instead of the last.** Under the causal mask the first token has seen only itself.
- **Forgetting to balance the classes.** With 87% normal messages, always answering "not spam" already scores 87%.
- **Freezing after replacing the head** freezes the new head too. Freeze first, then replace and unfreeze.
- **Training accuracy is not the real score.** The test set, never used for training or for choosing settings, is.
- **The "last token" is often padding.** Messages shorter than 120 tokens end in padding, so the prediction is read from a padding position. It works because that position still attends to every real token before it. More padding makes it harder: padding every message to 1,024 tokens (exercise 6.1) drops test accuracy to 78.33%.
- **Using softmax for the decision.** `argmax` on the raw scores gives the same answer; softmax only helps if you want probabilities.

## Check yourself

<details><summary>Why is the last token's output used for the class?</summary>

Causal attention lets each token see only the tokens before it. The last token is the only one that has attended to the entire message, so its vector carries the most information about it.

</details>

<details><summary>Why undersample the normal messages?</summary>

The raw data has 4,825 normal messages and 747 spam. A model could reach about 87% accuracy by always saying "not spam". Balancing to 747 of each makes the task, and the accuracy, honest.

</details>

<details><summary>Which parts of GPT-2 are trained in this chapter, and why not all of them?</summary>

The new 2-class head, the last transformer block and the final layer norm. The lower layers already capture general language, so training only the top is faster and works almost as well.

</details>

<details><summary>Why is accuracy reported but not used as the training objective?</summary>

Accuracy changes in jumps (a prediction is right or wrong), so it has no useful gradient. Cross-entropy changes smoothly with the scores, so the optimizer can follow it.

</details>

<details><summary>The new head outputs 2 numbers per token. For a batch of 8 messages of 120 tokens, what is the shape before and after picking the last token?</summary>

(8, 120, 2) before, (8, 2) after `[:, -1, :]`.

</details>

## Go further

- **Run it:** [notebook 06_finetune_classification](../../notebooks/06_finetune_classification.ipynb) builds the dataset and fine-tunes; our CPU run ends with exactly the book's accuracies.
- **Play with it:** compare the three ways of training in the [study site's fine-tuning section](https://rouaaguesmi1.github.io/undrestanding-llms/#finetune).
- **Build:** [a movie-review classifier](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch06/03_bonus_imdb-classification), the same method on 50,000 reviews (repository bonus).
- **Next:** [Chapter 7 · Fine-tuning to follow instructions](7-instructions.md)
