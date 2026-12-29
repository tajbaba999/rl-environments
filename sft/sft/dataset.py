from datasets import load_dataset

DATASET_NAME = "HuggingFaceH4/ultrafeedback_binarized"

def load_sft_dataset(split="train_sft", num_samples=1000):
    dataset = load_dataset(DATASET_NAME, split=split)

    dataset = dataset.shuffle(seed=42)

    dataset = dataset.select(range(min(num_samples, len(dataset))))

    return dataset


if __name__ == "__main__":
    dataset = load_sft_dataset()

    print(dataset)
    print(dataset[0]["messages"])
