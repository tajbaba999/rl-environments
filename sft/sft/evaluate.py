import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import

from sft.model import load_model, MODEL_NAME
from sft.dataset import load_sft_dataset, prepare_dataset


@torch.no_grad()
def evaluate(model_path, dataset, device):
    model, tokenizer = load_model(model_path)

    model.to(device)
    model.eval()

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        label_pad_token_id=-100
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        collate_fn=collator
    )

    total_loss = 0
    total_tokens = 0

    for batch in loader:
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        loss = model(**batch).loss

        tokens = (
            batch["labels"][:, 1:] != -100
        ).sum().item()

        total_loss += loss.item() * tokens
        total_tokens += tokens

    mean_loss = total_loss / total_tokens

    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss)
    }


def main():
    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"

    output = Path("checkpoints/qwen-sft")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    dataset = load_sft_dataset(
        split="test_sft",
        num_samples=100
    )

    dataset = prepare_dataset(dataset, tokenizer)

    if len(dataset) == 0:
        raise ValueError("No evaluation examples")

    results = {
        "evaluation_samples": len(dataset),
        "base": evaluate(MODEL_NAME, dataset, device),
        "sft": evaluate(str(output), dataset, device)
    }

    print(json.dumps(results, indent=2))

    (output / "results.json").write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    main()