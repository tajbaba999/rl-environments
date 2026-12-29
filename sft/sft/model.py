from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)   


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

def load_model(model_name=MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.paddeding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer

if __name__ == "__main__":
    model, tokenizer = load_model()
    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Parameters: {parameters:,}")
    print(model.config)