# Qwen SFT on UltraFeedback

This project teaches Qwen2.5-0.5B-Instruct to predict the final assistant answer
in an UltraFeedback conversation. Run the commands from the repository root
with your virtual environment active.

## Inspect the data

```bash
python -m pip install -r sft/requirements.txt
python -m sft.dataset
```

Look at the last two lines. The prompt's token IDs have labels of `-100`,
so the model sees the question without being scored on it. At the first
answer token, labels start matching input IDs. The model shifts these labels
internally to predict the next token. Padding also receives `-100`.

## Try an existing checkpoint

The default location is `checkpoints/qwen-sft-lora`. If you already trained
there, you can evaluate and ask questions immediately.

```bash
python -m sft.evaluate
python -m sft.inference --prompt "Explain gradient descent in two sentences."
```

Omit `--prompt` for an interactive session. Each question starts a new
conversation. Type `exit` to stop.

## Train a new checkpoint

Use a fresh folder for each run. The trainer refuses to overwrite existing
files. The following commands use the same folder throughout.

```bash
python -m sft.train --samples 1000 --out-dir checkpoints/qwen-run-2
python -m sft.evaluate --model-dir checkpoints/qwen-run-2
python -m sft.inference --model-dir checkpoints/qwen-run-2
```

Training samples 1,000 rows from `train_sft`. Evaluation samples 100 from
`test_sft`. Both skip conversations longer than 512 tokens by default.
Training saves the tokenizer, weights and `training_summary.json`.
Evaluation uses the saved length limit and writes `results.json` with
answer-token loss and perplexity for both models. Lower values indicate
better prediction of the held-out answers. Check generated responses too.

LoRA updates the attention query and value adapters. Defaults are one epoch,
batch size 1, eight accumulation steps and a learning rate of 0.0002.
The code selects CUDA, Apple MPS or CPU automatically.

For the full-weight experiment in the guide, use a machine with sufficient
memory for all gradients and AdamW states. The 1,024-token setting can be
demanding on a 16 GB Mac.

```bash
python -m sft.train --full-finetune --max-length 1024 --lr 2e-5 --out-dir checkpoints/qwen-sft
python -m sft.evaluate --model-dir checkpoints/qwen-sft
python -m sft.inference --model-dir checkpoints/qwen-sft
```

## Optional Hugging Face upload

Preview the card and files first. Add `--model-dir` to select another run.
LoRA uploads require the original base model at inference time.

```bash
python -m sft.push_to_hub --dry-run
hf auth login
python -m sft.push_to_hub --repo-id YOUR_USERNAME/Qwen2.5-0.5B-SFT-UltraFeedback --private
```

The last command uploads files. Existing repositories retain their visibility.
Run the local tests with `python -m unittest sft.test_sft`.
