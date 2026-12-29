"""Compare a saved LoRA adapter with its base model on held-out answers."""

import argparse
import json
import math
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from torch.utils.data import DataLoader
from transformers import DataCollatorForSeq2Seq

if __package__:
    from .dataset import load_sft_dataset, prepare_dataset
    from .model import DEFAULT_OUTPUT, get_device, load_model
else:
    from dataset import load_sft_dataset, prepare_dataset
    from model import DEFAULT_OUTPUT, get_device, load_model


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in loader:
        count = int((batch["labels"][:, 1:] != -100).sum())
        if not count:
            continue
        batch = {key: value.to(device) for key, value in batch.items()}
        loss = model(**batch, use_cache=False).loss.item()
        if not math.isfinite(loss):
            raise FloatingPointError("Non-finite evaluation loss")
        total_loss += loss * count
        total_tokens += count

    if not total_tokens:
        raise ValueError("No supervised tokens to evaluate")
    mean_loss = total_loss / total_tokens
    return {"loss": mean_loss, "perplexity": math.exp(mean_loss)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-samples", type=int, default=100, help="Rows before length filtering")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, help="Defaults to the training length limit")
    args = parser.parse_args()
    output = args.model_dir
    if args.num_samples < 1 or args.batch_size < 1:
        parser.error("Sample count and batch size must be positive")
    if not (output / "adapter_config.json").is_file():
        parser.error(f"No LoRA adapter in {output}. Run python -m sft.train or specify --model-dir.")

    summary = output / "training_summary.json"
    max_length = args.max_length
    if max_length is None:
        max_length = json.loads(summary.read_text())["max_length"] if summary.exists() else 256
    if max_length < 1:
        parser.error("--max-length must be positive")

    device = get_device()
    config = PeftConfig.from_pretrained(str(output))
    base, tokenizer = load_model(config.base_model_name_or_path, tokenizer_path=output)
    model = PeftModel.from_pretrained(base, str(output)).to(device)
    raw = load_sft_dataset(split="test_sft", num_samples=args.num_samples)
    dataset = prepare_dataset(raw, tokenizer, max_length)
    if not len(dataset):
        parser.error("No test examples fit. Increase --max-length or --num-samples.")
    print(f"Evaluating {len(dataset)} of {len(raw)} conversations on {device}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
    )

    # Both passes share the same weights, tokenization and batch order.
    with model.disable_adapter():
        baseline = evaluate(model, loader, device)
    results = {
        "evaluation_samples": len(dataset),
        "max_length": max_length,
        "base": baseline,
        "sft": evaluate(model, loader, device),
    }
    report = json.dumps(results, indent=2)
    print(report)
    (output / "results.json").write_text(report + "\n")


if __name__ == "__main__":
    main()
