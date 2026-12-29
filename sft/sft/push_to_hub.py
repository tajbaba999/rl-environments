"""Preview or upload a trained and evaluated SFT checkpoint to Hugging Face."""

import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

if __package__:
    from .model import DEFAULT_OUTPUT
else:
    from model import DEFAULT_OUTPUT


def model_card(config, results, adapter):
    method = "LoRA adapter" if adapter else "Full fine-tuning"
    return f"""---
base_model: {config['model_name']}
library_name: {'peft' if adapter else 'transformers'}
pipeline_tag: text-generation
datasets:
- {config['dataset']}
tags:
- supervised-fine-tuning
- pytorch
---

# {config['model_name'].split('/')[-1]} on UltraFeedback

{method} using a PyTorch training loop. Only the final assistant response
and its chat terminator contribute to the training loss.

| Training setting | Value |
| --- | --- |
| Conversations from train_sft | {config['examples_kept']} |
| Epochs | {config['epochs']} |
| Learning rate | {config['lr']} |
| Batch size | {config['batch_size']} |
| Gradient accumulation | {config['grad_accum']} |
| Maximum tokens | {config['max_length']} |

## Evaluation

Both models were scored on the same {results['evaluation_samples']} conversations
from test_sft, with a limit of {results['max_length']} tokens per conversation.

| Model | Answer loss | Perplexity |
| --- | ---: | ---: |
| Base | {results['base']['loss']:.4f} | {results['base']['perplexity']:.4f} |
| Fine-tuned | {results['sft']['loss']:.4f} | {results['sft']['perplexity']:.4f} |

These metrics measure prediction of reference answers on a filtered subset.
Generated answer quality and safety require separate evaluation.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-id", help="Hugging Face username/model-name")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--private", action="store_true", help="Create a private repository")
    args = parser.parse_args()
    folder = args.model_dir
    if not args.dry_run and not args.repo_id:
        parser.error("Provide --repo-id username/model-name to upload.")
    adapter = (folder / "adapter_config.json").is_file()
    names = ["tokenizer.json", "tokenizer_config.json", "training_summary.json", "results.json"]
    if adapter:
        names += ["adapter_config.json", "adapter_model.safetensors"]
    else:
        names += ["config.json", "model.safetensors"]
    for name in names:
        if not (folder / name).is_file() or (folder / name).is_symlink():
            parser.error(f"Missing or invalid {name}. Run training and evaluation first.")
    for name in ("generation_config.json", "chat_template.jinja", "special_tokens_map.json"):
        if (folder / name).is_file() and not (folder / name).is_symlink():
            names.append(name)
    weights = folder / ("adapter_model.safetensors" if adapter else "model.safetensors")
    if (folder / "results.json").stat().st_mtime < weights.stat().st_mtime:
        parser.error("Weights changed. Run evaluation again before uploading.")

    config = json.loads((folder / "training_summary.json").read_text())
    config.pop("output_dir", None)
    results = json.loads((folder / "results.json").read_text())
    card = model_card(config, results, adapter)
    files = {name: folder / name for name in names}
    files["training_summary.json"] = json.dumps(config, indent=2).encode()
    files["README.md"] = card.encode()
    if args.dry_run:
        print(card)
        print("Files:", *files)
        return

    api = HfApi()
    url = api.create_repo(args.repo_id, private=args.private, exist_ok=True)
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=source)
                  for name, source in files.items()]
    api.create_commit(repo_id=args.repo_id, operations=operations,
                      commit_message="Upload SFT checkpoint and evaluation")
    print(url)


if __name__ == "__main__":
    main()
