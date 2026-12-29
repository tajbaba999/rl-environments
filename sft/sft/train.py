"""Fine-tune Qwen on UltraFeedback answers using LoRA or full-model updates."""

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import set_seed

if __package__:
    from .dataset import DATASET_NAME, DEFAULT_LENGTH, make_loader, supervised_batches
    from .model import DEFAULT_OUTPUT, MODEL_NAME, add_lora, get_device, load_tokenizer, load_weights
else:
    from dataset import DATASET_NAME, DEFAULT_LENGTH, make_loader, supervised_batches
    from model import DEFAULT_OUTPUT, MODEL_NAME, add_lora, get_device, load_tokenizer, load_weights


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--num-samples", "--samples", type=int, default=1000,
                        help="Conversations to sample before filtering by length")
    parser.add_argument("--max-length", type=int, default=DEFAULT_LENGTH)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, help="Defaults to 2e-4 for LoRA or 2e-5 for full training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full-finetune", action="store_true", help="Update all model parameters")
    parser.add_argument("--output-dir", "--out-dir", type=Path)
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = DEFAULT_OUTPUT.with_name("qwen-sft") if args.full_finetune else DEFAULT_OUTPUT
    if args.lr is None:
        args.lr = 2e-5 if args.full_finetune else 2e-4
    if min(args.num_samples, args.max_length, args.batch_size, args.grad_accum, args.epochs) < 1:
        parser.error("Training counts and maximum length must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be finite and positive")
    return args


def train_epoch(model, loader, optimizer, device, grad_accum):
    """Average gradients by answer token count, including the final partial group."""
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_tokens = pending_tokens = 0

    for step, (batch, count) in enumerate(supervised_batches(loader, device), 1):
        loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at batch {step}")
        (loss * count).backward()
        pending_tokens += count
        total_loss += loss.item() * count
        total_tokens += count

        if step % grad_accum and step != len(loader):
            continue
        for param in trainable:
            if param.grad is not None:
                param.grad.div_(pending_tokens)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        pending_tokens = 0
        print(f"Batch {step}/{len(loader)} | mean loss {total_loss / total_tokens:.4f}")

    if not total_tokens:
        raise ValueError("No supervised tokens in training set")
    return total_loss / total_tokens


def main():
    args = parse_args()
    output = args.output_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise SystemExit(f"{output} is not empty. Choose a new --output-dir to preserve existing files.")
    set_seed(args.seed)
    device = get_device()
    print(f"Training {args.model_name} on {device}")
    tokenizer = load_tokenizer(args.model_name)
    loader = make_loader(tokenizer, "train_sft", args.num_samples, args.max_length,
                         args.batch_size, args.seed)
    model = load_weights(args.model_name, tokenizer)
    if args.full_finetune:
        model.float()
    else:
        model = add_lora(model)
        model.print_trainable_parameters()
    model.to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr, foreach=False
    )

    losses = []
    for epoch in range(args.epochs):
        print(f"Epoch {epoch + 1}/{args.epochs}")
        losses.append(train_epoch(model, loader, optimizer, device, args.grad_accum))

    output.mkdir(parents=True, exist_ok=True)
    if args.full_finetune:
        model.save_pretrained(output)
    else:
        # Training never adds vocabulary entries. Only the adapters changed.
        model.save_pretrained(output, save_embedding_layers=False)
    tokenizer.save_pretrained(output)
    summary = vars(args) | {
        "output_dir": str(output),
        "dataset": DATASET_NAME,
        "examples_kept": len(loader.dataset),
        "epoch_losses": losses,
    }
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved checkpoint to {output}")


if __name__ == "__main__":
    main()
