"""Load the verified local base model; never fall back to an unpinned Hub ID."""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_MODEL_DIR = "models/base/Qwen2.5-1.5B-Instruct"


def _local_model_path(model_dir):
    """Resolve a configured base directory and require it to stay in this project."""
    candidate = Path(model_dir)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError(f"Refusing to load a base model outside the project root: {resolved}") from exc
    if not resolved.exists() or not any(resolved.iterdir()):
        raise FileNotFoundError(
            f"Verified local base model not found at {resolved}. "
            "Run `python -m src.training.download_model` first; remote fallback is disabled."
        )
    return resolved


def load_base(model_dir=LOCAL_MODEL_DIR, quantized=False):
    path = _local_model_path(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    kwargs = {"device_map": "auto", "torch_dtype": torch.float16}
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    return model, tokenizer
