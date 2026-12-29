"""Compare original Qwen or an older LoRA adapter with a fine-tuned adapter."""

import argparse
import filecmp
from pathlib import Path

from peft import PeftConfig, PeftModel

if __package__:
    from .inference import generate
    from .model import DEFAULT_OUTPUT, get_device, load_model
else:
    from inference import generate
    from model import DEFAULT_OUTPUT, get_device, load_model


def prompts(prompt):
    if prompt is not None:
        yield prompt
        return
    while True:
        try:
            text = input("\nEnter prompt (exit to stop): ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text.lower() in {"exit", "quit"}:
            return
        if text:
            yield text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_OUTPUT, help="SFT adapter")
    parser.add_argument("--old-dir", type=Path, help="Replace original Qwen with an older adapter")
    parser.add_argument("--prompt", help="Compare one prompt and exit")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    current, old = args.model_dir, args.old_dir
    for path in (current, old):
        if path is not None and not (path / "adapter_config.json").is_file():
            parser.error(f"No LoRA adapter found in {path}")

    base_name = PeftConfig.from_pretrained(str(current)).base_model_name_or_path
    if old:
        if PeftConfig.from_pretrained(str(old)).base_model_name_or_path != base_name:
            parser.error("Both adapters must use the same base model")
        weights = "adapter_model.safetensors"
        if (old / weights).is_file() and (current / weights).is_file():
            if filecmp.cmp(old / weights, current / weights, shallow=False):
                print("The adapters have identical weights. Expect matching responses.")

    # Use one copy of the base weights and the same chat template for both passes.
    base, tokenizer = load_model(base_name, tokenizer_path=current)
    model = PeftModel.from_pretrained(base, str(current))
    if old:
        model.load_adapter(str(old), adapter_name="previous")
    model.to(get_device()).eval()
    print(f"Comparing {old or base_name} with {current} on {model.device}")

    for prompt in prompts(args.prompt):
        print(f"\n=== {'OLD ADAPTER' if old else 'BASE MODEL'} ===")
        if old:
            model.set_adapter("previous")
            print(generate(model, tokenizer, prompt, args.max_new_tokens))
            model.set_adapter("default")
        else:
            with model.disable_adapter():
                print(generate(model, tokenizer, prompt, args.max_new_tokens))
        print("\n=== SFT MODEL ===")
        print(generate(model, tokenizer, prompt, args.max_new_tokens))


if __name__ == "__main__":
    main()
