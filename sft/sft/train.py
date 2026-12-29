"""Supervised fine-tuning of Qwen with LoRA on UltraFeedback conversations."""

import argparse
import json
import math
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import DataCollatorForSeq2Seq, set_seed

if __package__:
    from .dataset import DATASET_NAME, load_sft_dataset, prepare_dataset
    from .model import DEFAULT_OUTPUT, MODEL_NAME, get_device, load_model
else:
    # Direct execution from an editor puts this directory on sys.path.
    from dataset import DATASET_NAME, load_sft_dataset, prepare_dataset
    from model import DEFAULT_OUTPUT, MODEL_NAME, get_device, load_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--num-samples", type=int, default=1000, help="Rows before length filtering")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    if min(args.num_samples, args.max_length, args.batch_size, args.grad_accum, args.epochs) < 1:
        parser.error("Sample count, length, batch size, accumulation and epochs must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be positive")
    return args


def train_epoch(model, loader, optimizer, device, grad_accum):
    if not len(loader):
        raise ValueError("No training batches")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_tokens = pending_tokens = 0

    for step, batch in enumerate(loader, start=1):
        # Causal LM loss averages over the unmasked, shifted target tokens.
        count = int((batch["labels"][:, 1:] != -100).sum())
        if not count:
            raise ValueError(f"No supervised tokens at batch {step}")
        batch = {key: value.to(device) for key, value in batch.items()}
        loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at batch {step}")
        (loss * count).backward()
        total_loss += loss.item() * count
        total_tokens += count
        pending_tokens += count

        if step % grad_accum == 0 or step == len(loader):
            # Normalize by actual answer tokens, including a partial last group.
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.div_(pending_tokens)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pending_tokens = 0
            print(f"Batch {step}/{len(loader)} | mean loss {total_loss / total_tokens:.4f}")

    return total_loss / total_tokens


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Training on {device}")
    model, tokenizer = load_model(args.model_name)
    raw = load_sft_dataset(num_samples=args.num_samples, seed=args.seed)
    dataset = prepare_dataset(raw, tokenizer, args.max_length)
    print(f"Keeping {len(dataset)} of {len(raw)} conversations")
    if not len(dataset):
        raise ValueError("No examples fit. Increase --max-length or --num-samples.")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
    )
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, config).to(device)
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad), lr=args.lr
    )

    losses = []
    for epoch in range(args.epochs):
        print(f"Epoch {epoch + 1}/{args.epochs}")
        losses.append(train_epoch(model, loader, optimizer, device, args.grad_accum))

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    summary = vars(args) | {
        "dataset": DATASET_NAME,
        "examples_kept": len(dataset),
        "epoch_losses": losses,
    }
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved LoRA adapter and tokenizer to {output}")


if __name__ == "__main__":
    main()
