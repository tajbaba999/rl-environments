from datasets import load_dataset

DATASET_NAME = "HuggingFaceH4/ultrafeedback_binarized"


def load_sft_dataset(split="train_sft", num_samples=1000, seed=42):
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    dataset = load_dataset(DATASET_NAME, split=split)
    dataset = dataset.shuffle(seed=seed)
    return dataset.select(range(min(num_samples, len(dataset))))


def tokenize_example(example, tokenizer):
    """Supervise only the final assistant response, including its end marker."""
    messages = example["messages"]
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("Expected a prompt followed by an assistant answer")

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
        "labels": [-100] * len(prompt) + tokens[len(prompt):],
    }


def prepare_dataset(dataset, tokenizer, max_length=1024):
    dataset = dataset.map(
        tokenize_example,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=dataset.column_names,
    )
    return dataset.filter(
        lambda example: len(example["input_ids"]) <= max_length
        and any(token != -100 for token in example["labels"][1:])
    )


if __name__ == "__main__":
    dataset = load_sft_dataset()
    print(dataset)
    print(dataset[0]["messages"])
