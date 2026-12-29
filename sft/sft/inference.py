"""Generate answers with a local SFT checkpoint."""

import argparse
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel

if __package__:
    from .model import DEFAULT_OUTPUT, get_device, load_model
else:
    from model import DEFAULT_OUTPUT, get_device, load_model


@torch.inference_mode()
def generate(model, tokenizer, prompt, max_new_tokens):
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    output = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompt", help="Answer one question and exit")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    path = args.model_dir
    if (path / "adapter_config.json").is_file():
        config = PeftConfig.from_pretrained(str(path))
        base, tokenizer = load_model(config.base_model_name_or_path, tokenizer_path=path)
        model = PeftModel.from_pretrained(base, str(path))
    elif (path / "config.json").is_file():
        model, tokenizer = load_model(path)
    else:
        parser.error(f"No checkpoint in {path}. Train first or pass --model-dir.")
    model.to(get_device()).eval()
    if args.prompt is not None:
        print(generate(model, tokenizer, args.prompt, args.max_new_tokens))
        return
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.lower() in {"exit", "quit"}:
            break
        if prompt:
            print("Assistant:", generate(model, tokenizer, prompt, args.max_new_tokens))


if __name__ == "__main__":
    main()
