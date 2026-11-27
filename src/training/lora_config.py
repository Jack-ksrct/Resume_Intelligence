from peft import LoraConfig


def get_lora_config(config=None):
    config = config or {}
    return LoraConfig(
        r=config.get("lora_r", 8),
        lora_alpha=config.get("lora_alpha", 16),
        lora_dropout=config.get("lora_dropout", 0.05),
        bias=config.get("lora_bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=config.get(
            "lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]
        ),
    )
