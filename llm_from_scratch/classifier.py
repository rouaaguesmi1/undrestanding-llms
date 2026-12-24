# Adapted from Sebastian Raschka's LLMs-from-scratch (https://github.com/rasbt/LLMs-from-scratch),
# Apache License 2.0, Copyright 2023-2026 Sebastian Raschka. Changed here: see NOTICE.md.
"""Chapter 6 - fine-tuning GPT-2 to classify SMS messages as spam / not spam.

Recipe:
1. balance the dataset (747 spam + 747 ham), split 70/10/20, pad every message to the same length
2. load pretrained GPT-2, freeze it, swap the 50,257-word output head for a 2-class head
3. unfreeze only the last transformer block + final LayerNorm (+ the new head), train 5 epochs
4. classify using the output at the LAST token: thanks to the causal mask it is the only
   position that has "read" the whole message.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from .paths import DATA_DIR, download_file

SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SPAM_BACKUP_URL = "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip"
SPAM_DIR = DATA_DIR / "sms_spam"


def download_spam_data(target_dir: Path = SPAM_DIR) -> Path:
    """Download + unzip the UCI SMS Spam Collection (5,572 messages). Returns the .tsv path."""
    tsv = Path(target_dir) / "SMSSpamCollection.tsv"
    if tsv.exists():
        return tsv
    zip_path = Path(target_dir) / "sms_spam_collection.zip"
    download_file(SPAM_URL, zip_path, backup_urls=[SPAM_BACKUP_URL])
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract("SMSSpamCollection", target_dir)
    (Path(target_dir) / "SMSSpamCollection").replace(tsv)
    return tsv


def load_spam_dataframe() -> pd.DataFrame:
    return pd.read_csv(download_spam_data(), sep="\t", header=None, names=["Label", "Text"])


def create_balanced_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Undersample 'ham' to the number of 'spam' messages (747 each)."""
    num_spam = df[df["Label"] == "spam"].shape[0]
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)
    return pd.concat([ham_subset, df[df["Label"] == "spam"]])


def random_split(df: pd.DataFrame, train_frac: float, validation_frac: float):
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)  # shuffle
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)
    return df[:train_end], df[train_end:validation_end], df[validation_end:]


def prepare_spam_splits(target_dir: Path = SPAM_DIR) -> dict[str, Path]:
    """Book section 6.2 end to end: writes train.csv / validation.csv / test.csv (1045/149/300 rows)."""
    paths = {name: Path(target_dir) / f"{name}.csv" for name in ("train", "validation", "test")}
    if all(p.exists() for p in paths.values()):
        return paths
    balanced = create_balanced_dataset(load_spam_dataframe())
    balanced["Label"] = balanced["Label"].map({"ham": 0, "spam": 1})
    for name, part in zip(paths, random_split(balanced, 0.7, 0.1)):
        part.to_csv(paths[name], index=None)
    return paths


class SpamDataset(Dataset):
    """Tokenizes every message and pads it with <|endoftext|> (50256) to a common length."""

    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)
        self.encoded_texts = [tokenizer.encode(text) for text in self.data["Text"]]
        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            self.encoded_texts = [t[:self.max_length] for t in self.encoded_texts]  # truncate
        self.encoded_texts = [t + [pad_token_id] * (self.max_length - len(t)) for t in self.encoded_texts]

    def __getitem__(self, index):
        label = self.data.iloc[index]["Label"]
        return (torch.tensor(self.encoded_texts[index], dtype=torch.long),
                torch.tensor(label, dtype=torch.long))

    def __len__(self):
        return len(self.data)

    def _longest_encoded_length(self):
        return max(len(t) for t in self.encoded_texts)


def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    correct_predictions, num_examples = 0, 0
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        input_batch, target_batch = input_batch.to(device), target_batch.to(device)
        with torch.no_grad():
            logits = model(input_batch)[:, -1, :]  # logits of the last token only
        predicted_labels = torch.argmax(logits, dim=-1)
        num_examples += predicted_labels.shape[0]
        correct_predictions += (predicted_labels == target_batch).sum().item()
    return correct_predictions / num_examples


def calc_loss_batch(input_batch, target_batch, model, device):
    """Classification loss: cross-entropy on the last token's 2 logits."""
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :]
    return torch.nn.functional.cross_entropy(logits, target_batch)


def calc_loss_loader(data_loader, model, device, num_batches=None):
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    total_loss = 0.0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def train_classifier_simple(model, train_loader, val_loader, optimizer, device,
                            num_epochs, eval_freq, eval_iter):
    """Same skeleton as ``train_model_simple`` but tracks examples seen and accuracy per epoch."""
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch + 1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter)
        val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=eval_iter)
        print(f"Training accuracy: {train_accuracy * 100:.2f}% | Validation accuracy: {val_accuracy * 100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id=50256):
    """Classify one message: 'spam' or 'not spam' (book listing 6.12)."""
    model.eval()
    input_ids = tokenizer.encode(text)
    # FIX vs. printed book: the book reads pos_emb.weight.shape[1] (= emb_dim, 768). The context
    # length is shape[0] (1024). Harmless with max_length=120, but wrong in general.
    supported_context_length = model.pos_emb.weight.shape[0]
    max_length = supported_context_length if max_length is None else max_length
    input_ids = input_ids[:min(max_length, supported_context_length)]
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    return "spam" if torch.argmax(logits, dim=-1).item() == 1 else "not spam"
