"""Prepare complete UltraFeedback conversations for causal language modeling."""

from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorForSeq2Seq

DATASET_NAME = "HuggingFaceH4/ultrafeedback_binarized"
IGNORE_INDEX = -100
DEFAULT_LENGTH = 512


def load_sft_dataset(split="train_sft", num_samples=1000, seed=42):
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    dataset = load_dataset(DATASET_NAME, split=split).shuffle(seed=seed)
    return dataset.select(range(min(num_samples, len(dataset))))


def tokenize_example(example, tokenizer):
    """Mask the prompt, including the assistant header. Keep the answer terminator."""
    messages = example["messages"]
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("Expected a prompt followed by an assistant answer")
    if not messages[-1]["content"].strip():
        return {"input_ids": [], "attention_mask": [], "labels": []}

    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False
    )
    tokens = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, return_dict=False
    )
    if tokens[:len(prompt)] != prompt:
        raise ValueError("Chat template does not preserve the assistant prompt prefix")

    return {
        "input_ids": tokens,
        "attention_mask": [1] * len(tokens),
        "labels": [IGNORE_INDEX] * len(prompt) + tokens[len(prompt):],
    }


def prepare_dataset(dataset, tokenizer, max_length=DEFAULT_LENGTH):
    encoded = dataset.map(
        tokenize_example,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=dataset.column_names,
    )
    return encoded.filter(
        lambda row: len(row["input_ids"]) <= max_length
        and any(label != IGNORE_INDEX for label in row["labels"][1:])
    )


def make_loader(tokenizer, split, num_samples, max_length, batch_size, seed):
    raw = load_sft_dataset(split, num_samples, seed)
    dataset = prepare_dataset(raw, tokenizer, max_length)
    print(f"{split}: kept {len(dataset)} of {len(raw)} conversations")
    if not len(dataset):
        raise ValueError(f"No usable {split} examples. Increase --max-length or --num-samples.")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train_sft",
        collate_fn=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=IGNORE_INDEX),
    )


def supervised_batches(loader, device):
    """Count the labels after the causal shift, excluding prompts and padding."""
    for batch in loader:
        count = int((batch["labels"][:, 1:] != IGNORE_INDEX).sum())
        if not count:
            raise ValueError("No supervised tokens in batch")
        yield {key: value.to(device) for key, value in batch.items()}, count


if __name__ == "__main__":
    if __package__:
        from .model import MODEL_NAME, load_tokenizer
    else:
        from model import MODEL_NAME, load_tokenizer

    tokenizer = load_tokenizer(MODEL_NAME)
    dataset = prepare_dataset(load_sft_dataset(num_samples=32), tokenizer)
    row = dataset[0]
    start = next(i for i, label in enumerate(row["labels"]) if label != IGNORE_INDEX)
    print("Prompt (ignored)", tokenizer.decode(row["input_ids"][:start]))
    print("Target (supervised)", tokenizer.decode(row["labels"][start:]))
    window = slice(max(0, start - 5), start + 5)
    print("At the prompt/answer boundary")
    print("input_ids", row["input_ids"][window])
    print("labels   ", row["labels"][window])
