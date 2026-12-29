"""Model loading and device selection shared by training and evaluation."""

from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "checkpoints" / "qwen-sft-lora"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokenizer(source):
    tokenizer = AutoTokenizer.from_pretrained(source)
    if not tokenizer.chat_template:
        raise ValueError("Choose an instruction model with a chat template.")
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs a padding or end-of-sequence token.")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_weights(source, tokenizer):
    model = AutoModelForCausalLM.from_pretrained(source)
    model.config.pad_token_id = tokenizer.pad_token_id
    return model


def load_model(model_name=MODEL_NAME, tokenizer_path=None):
    tokenizer = load_tokenizer(tokenizer_path or model_name)
    return load_weights(model_name, tokenizer), tokenizer


def add_lora(model):
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
    )
    return get_peft_model(model, config)


if __name__ == "__main__":
    model, tokenizer = load_model()
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(model.config)
