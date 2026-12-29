from datasets import load_dataset

DATASET_NAME = "HuggingFaceH4/ultrafeedback_binarized"

def load_sft_dataset(split="train_sft", num_samples=1000):
    dataset = load_dataset(DATASET_NAME, split=split)
    dataset = dataset.shuffle(seed=42)
    dataset = dataset.select(range(min(num_samples, len(dataset))))
    return dataset

def prepare_dataset(dataset, tokenizer, max_length=1024):
    dataset = dataset.map(lambda example : tokenize_example(
        example,
        tokenizer,
        ),
        remove_columns=dataset.column_names
    )


    dataset = dataset.filter(
        lambda example: (
            len(example["input_ids"]) <= max_length
            and any(
                token != 100
                for token in example["labels"]
            )
        )
    )

    return dataset

if __name__ == "__main__":
    dataset = load_sft_dataset()

    print(dataset)
    print(dataset[0]["messages"])
