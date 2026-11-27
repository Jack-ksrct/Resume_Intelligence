from pathlib import Path
import json
import time

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

ACTIVE_ADAPTER_FILE = Path("models/active_adapter.json")
DEFAULT_ADAPTER = "models/qlora_adapter_v2"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _inside_project(path, label):
    """Resolve a model path relative to the project and require it to stay inside it."""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError(f"Refusing to load {label} outside the project root: {resolved}") from exc
    return resolved


def active_adapter_dir():
    """Read the promoted adapter pointer, falling back to the last known adapter."""
    try:
        return json.loads(ACTIVE_ADAPTER_FILE.read_text(encoding="utf-8"))["adapter_dir"]
    except (OSError, KeyError, json.JSONDecodeError):
        return DEFAULT_ADAPTER


def load_finetuned(base_dir="models/base/Qwen2.5-1.5B-Instruct", adapter_dir=None):
    requested_adapter = adapter_dir or active_adapter_dir()
    base_dir = _inside_project(base_dir, "base model")
    adapter_dir = _inside_project(requested_adapter, "adapter")
    if not Path(adapter_dir,"adapter_config.json").exists(): raise FileNotFoundError(f"QLoRA adapter not found: {requested_adapter}")
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    model=AutoModelForCausalLM.from_pretrained(base_dir,device_map="auto",torch_dtype=torch.float16,quantization_config=quant)
    return PeftModel.from_pretrained(model,adapter_dir),AutoTokenizer.from_pretrained(adapter_dir)

class _TimeoutStoppingCriteria(StoppingCriteria):
    """Stop generation after a cooperative wall-clock deadline."""

    def __init__(self, deadline):
        self.deadline = deadline

    def __call__(self, input_ids, scores, **kwargs):
        return time.monotonic() >= self.deadline


def generate(
    prompt,
    model=None,
    tokenizer=None,
    max_new_tokens=512,
    system_prompt="You are a resume intelligence assistant. Extract only supported facts.",
    max_seconds=None,
):
    """Generate text, optionally stopping at a cooperative time limit."""
    if model is None:
        model, tokenizer = load_finetuned()
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    stopping_criteria = None
    if max_seconds is not None and max_seconds > 0:
        stopping_criteria = StoppingCriteriaList(
            [_TimeoutStoppingCriteria(time.monotonic() + float(max_seconds))]
        )
    y = model.generate(
        **encoded,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        stopping_criteria=stopping_criteria,
    )
    return tokenizer.decode(y[0][encoded["input_ids"].shape[-1]:], skip_special_tokens=True)
