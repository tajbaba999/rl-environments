"""Compare a saved adapter or full checkpoint with its base model on test_sft."""

import argparse
import json
import math
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel

if __package__:
    from .dataset import DEFAULT_LENGTH, make_loader, supervised_batches
    from .model import DEFAULT_OUTPUT, get_device, load_tokenizer, load_weights
else:
    from dataset import DEFAULT_LENGTH, make_loader, supervised_batches
    from model import DEFAULT_OUTPUT, get_device, load_tokenizer, load_weights


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch, count in supervised_batches(loader, device):
        loss = model(**batch, use_cache=False).loss.item()
        if not math.isfinite(loss):
            raise FloatingPointError("Non-finite evaluation loss")
        total_loss += loss * count
        total_tokens += count

    if not total_tokens:
        raise ValueError("No supervised tokens to evaluate")
    mean_loss = total_loss / total_tokens
    return {"loss": mean_loss, "perplexity": math.exp(mean_loss)}


def compare(output, base_name, tokenizer, loader, device):
    base = load_weights(base_name, tokenizer)
    if (output / "adapter_config.json").is_file():
        model = PeftModel.from_pretrained(base, str(output)).to(device)
        with model.disable_adapter():
            baseline = evaluate(model, loader, device)
    else:
        # Release the base model before loading a second full set of weights.
        baseline = evaluate(base.to(device), loader, device)
        del base
        model = load_weights(output, tokenizer).to(device)
    return baseline, evaluate(model, loader, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-samples", "--samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, help="Defaults to the training length limit")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.model_dir
    summary_path = output / "training_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    length = args.max_length if args.max_length is not None else summary.get("max_length", DEFAULT_LENGTH)
    if min(args.num_samples, args.batch_size, length) < 1:
        parser.error("Sample count, batch size and maximum length must be positive")
    if (output / "adapter_config.json").is_file():
        base_name = PeftConfig.from_pretrained(str(output)).base_model_name_or_path
    elif (output / "config.json").is_file() and summary.get("model_name"):
        base_name = summary["model_name"]
    else:
        parser.error(f"No SFT checkpoint in {output}. Train first or specify --model-dir.")

    device = get_device()
    print(f"Evaluating {base_name} on {device}")
    tokenizer = load_tokenizer(output)
    loader = make_loader(tokenizer, "test_sft", args.num_samples, length, args.batch_size, args.seed)
    baseline, tuned = compare(output, base_name, tokenizer, loader, device)
    results = {
        "evaluation_samples": len(loader.dataset),
        "max_length": length,
        "seed": args.seed,
        "base": baseline,
        "sft": tuned,
    }
    report = json.dumps(results, indent=2, allow_nan=False)
    print(report)
    (output / "results.json").write_text(report + "\n")


if __name__ == "__main__":
    main()
