# Adapted from Sebastian Raschka's LLMs-from-scratch (https://github.com/rasbt/LLMs-from-scratch),
# Apache License 2.0, Copyright 2023-2026 Sebastian Raschka. Changed here: see NOTICE.md.
"""Chapter 7 - instruction fine-tuning: from "continue this text" to "follow this instruction".

Every training example is an (instruction, optional input, output) triple written in a fixed
prompt template (Alpaca style). The model is trained with the SAME next-token loss as in
pretraining; only the data changes. Padding positions get the label -100, which PyTorch's
cross_entropy ignores.
"""
from __future__ import annotations

import json
import urllib.request

import torch
from torch.utils.data import Dataset

from .paths import DATA_DIR, download_file

INSTRUCTION_DATA_URL = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
                        "ch07/01_main-chapter-code/instruction-data.json")


def load_instruction_data(path=None) -> list[dict]:
    """1,100 (instruction, input, output) examples. Keys: 'instruction', 'input', 'output'."""
    path = path or DATA_DIR / "instruction-data.json"
    download_file(INSTRUCTION_DATA_URL, path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_instruction_data(data: list[dict]):
    """85% train / 10% test / 5% validation -> 935 / 110 / 55 (book section 7.2)."""
    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.1)
    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:]
    return train_data, val_data, test_data


def format_input(entry: dict) -> str:
    """Alpaca-style prompt: instruction (+ input). The response is appended separately."""
    instruction_text = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


def format_response(entry: dict) -> str:
    return f"\n\n### Response:\n{entry['output']}"


def format_input_phi3(entry: dict) -> str:
    """Exercise 7.1: the shorter Phi-3 prompt style."""
    input_text = f"\n{entry['input']}" if entry["input"] else ""
    return f"<|user|>\n{entry['instruction']}{input_text}"


def format_response_phi3(entry: dict) -> str:
    return f"\n<|assistant|>:\n{entry['output']}"


class InstructionDataset(Dataset):
    """Pre-tokenizes prompt + response for every entry (book listing 7.4)."""

    def __init__(self, data, tokenizer, style: str = "alpaca"):
        fmt_in, fmt_out = (format_input, format_response) if style == "alpaca" else (format_input_phi3, format_response_phi3)
        self.data = data
        self.encoded_texts = [tokenizer.encode(fmt_in(entry) + fmt_out(entry)) for entry in data]

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=None, device="cpu"):
    """Turn a list of token lists into (inputs, targets) tensors (book listing 7.5).

    1. append one <|endoftext|> so the model learns where an answer ends
    2. pad every sequence to the longest one in THIS batch (not the whole dataset)
    3. targets = inputs shifted by one
    4. keep the first padding token in the targets, replace the rest by -100 (ignored by the loss)
    """
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []
    for item in batch:
        new_item = item.copy() + [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        if allowed_max_length is not None:
            inputs, targets = inputs[:allowed_max_length], targets[:allowed_max_length]
        inputs_lst.append(inputs)
        targets_lst.append(targets)
    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)


def extract_response(generated_text: str, input_text: str) -> str:
    """Strip the prompt and the '### Response:' header from the model's generated text."""
    return generated_text[len(input_text):].replace("### Response:", "").strip()


# --------------------------------------------------------------------------------------
# Section 7.8: automatic evaluation with a bigger LLM as judge (Llama 3 via Ollama)
# --------------------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"


def ollama_is_running(base_url: str = OLLAMA_URL) -> bool:
    """True if an Ollama server answers (the book checks the process list with psutil instead)."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def query_model(prompt, model="llama3", url=f"{OLLAMA_URL}/api/chat"):
    """Send one prompt to a local Ollama model; deterministic settings as in the book."""
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"seed": 123, "temperature": 0, "num_ctx": 2048},
    }
    request = urllib.request.Request(url, data=json.dumps(data).encode("utf-8"), method="POST")
    request.add_header("Content-Type", "application/json")
    response_data = ""
    with urllib.request.urlopen(request) as response:
        for line in response:  # Ollama streams one JSON object per line
            if line.strip():
                response_data += json.loads(line.decode("utf-8"))["message"]["content"]
    return response_data


def generate_model_scores(json_data, json_key, model="llama3"):
    """Ask the judge model for a 0-100 score for every entry's ``json_key`` response."""
    from tqdm.auto import tqdm

    scores = []
    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            " on a scale from 0 to 100, where 100 is the best score. "
            "Respond with the integer number only."
        )
        score = query_model(prompt, model)
        try:
            scores.append(int(score))
        except ValueError:
            print(f"Could not convert score: {score}")
    return scores
