from datasets import load_dataset

DATASET_NAME = "tatsu-lab/alpaca"


def load_sft_dataset(num_samples=1000):
    dataset = load_dataset(
        DATASET_NAME,
        split="train_sft",
        streaming=True,
    )

    dataset = dataset.shuffle(seed=42, buffer_size=1000)
    dataset = dataset.take(num_samples)

    return dataset

if __name__ == "__main__":
    dataset = load_sft_dataset()
    print(next(iter(dataset))["messages"])