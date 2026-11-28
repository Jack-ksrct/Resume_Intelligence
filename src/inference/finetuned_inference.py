from pathlib import Path
import functools
import json
import os
import time
import urllib.error
import urllib.request

try:
    import torch
except ImportError:  # The cloud UI does not need PyTorch.
    torch = None
try:
    from peft import PeftModel
except ImportError:  # Peft is only needed for local adapter loading.
    PeftModel = None
try:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        StoppingCriteria,
        StoppingCriteriaList,
    )
except ImportError:
    AutoModelForCausalLM = None
    AutoTokenizer = None
    BitsAndBytesConfig = None
    StoppingCriteria = object
    StoppingCriteriaList = None

ACTIVE_ADAPTER_FILE = Path("models/active_adapter.json")
DEFAULT_ADAPTER = "models/qlora_adapter_v2"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HF_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REMOTE_TOKENIZER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def remote_base_url():
    """Return the laptop model-service base URL when cloud mode is enabled."""
    return os.environ.get("MODEL_API_URL", "").strip().rstrip("/")


def _require_local_runtime():
    if torch is None or AutoModelForCausalLM is None:
        raise RuntimeError(
            "Local model dependencies are unavailable. Install requirements-laptop.txt "
            "or set MODEL_API_URL to use the laptop model service."
        )


def _hf_runtime_kwargs():
    """Return optional Hugging Face auth/revision arguments from the environment."""
    kwargs = {}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        kwargs["token"] = token
    revision = os.environ.get("HF_MODEL_REVISION", "").strip()
    if revision:
        kwargs["revision"] = revision
    return kwargs


def _quantization_config():
    """Share the same NF4 4-bit setup for local and hosted inference."""
    _require_local_runtime()
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def _load_hf_merged(model_id):
    """Load a standalone merged model hosted on Hugging Face."""
    _require_local_runtime()
    kwargs = _hf_runtime_kwargs()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.float16,
        quantization_config=_quantization_config(),
        **kwargs,
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    except OSError:
        base_id = os.environ.get("HF_BASE_MODEL_ID", DEFAULT_HF_BASE_MODEL).strip()
        tokenizer = AutoTokenizer.from_pretrained(base_id, **kwargs)
    return model, tokenizer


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


class RemoteModel:
    """Handle used by the cloud UI. All generation is delegated over HTTPS."""

    device = "remote"


@functools.lru_cache(maxsize=1)
def _remote_tokenizer():
    """Load tokenizer files only, so cloud prompts keep the same 768-token window."""
    if AutoTokenizer is None:
        raise RuntimeError("transformers is required to build task prompts in cloud mode")
    model_id = os.environ.get("REMOTE_TOKENIZER_MODEL", "").strip() or REMOTE_TOKENIZER_MODEL
    return AutoTokenizer.from_pretrained(model_id)


def load_finetuned(base_dir="models/base/Qwen2.5-1.5B-Instruct", adapter_dir=None):
    """Return a model/tokenizer pair for local, HF or laptop-service inference.

    MODEL_API_URL selects cloud mode: no model weights are loaded here, and the
    tokenizer comes from the public base repo so prompts stay identical. With
    MODEL_API_URL unset, the original local v2 adapter path is used unchanged.
    """
    if remote_base_url():
        return RemoteModel(), _remote_tokenizer()

    hf_model_id = os.environ.get("HF_MODEL_ID", "").strip()
    if hf_model_id:
        return _load_hf_merged(hf_model_id)

    _require_local_runtime()
    requested_adapter = adapter_dir or active_adapter_dir()
    base_dir = _inside_project(base_dir, "base model")
    adapter_dir = _inside_project(requested_adapter, "adapter")
    if not Path(adapter_dir, "adapter_config.json").exists():
        raise FileNotFoundError(f"QLoRA adapter not found: {requested_adapter}")
    model = AutoModelForCausalLM.from_pretrained(
        base_dir,
        device_map="auto",
        torch_dtype=torch.float16,
        quantization_config=_quantization_config(),
    )
    return PeftModel.from_pretrained(model, adapter_dir), AutoTokenizer.from_pretrained(adapter_dir)


class _TimeoutStoppingCriteria(StoppingCriteria):
    """Stop generation after a cooperative wall-clock deadline."""

    def __init__(self, deadline):
        self.deadline = deadline

    def __call__(self, input_ids, scores, **kwargs):
        return time.monotonic() >= self.deadline


def _generate_remote(base, prompt, max_new_tokens, system_prompt, max_seconds):
    """Post one generation request to the token-protected laptop service."""
    token = os.environ.get("MODEL_API_TOKEN", "").strip()
    payload = json.dumps(
        {
            "prompt": prompt,
            "max_new_tokens": int(max_new_tokens),
            "system_prompt": system_prompt,
            "max_seconds": float(max_seconds) if max_seconds else None,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base}/generate",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    timeout = max(30.0, float(max_seconds or 120) + 30.0)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Model service returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach the model service at {base}: {exc.reason}") from exc
    text = body.get("text")
    if not isinstance(text, str):
        raise RuntimeError("Model service returned an unexpected response")
    return text


def generate(
    prompt,
    model=None,
    tokenizer=None,
    max_new_tokens=512,
    system_prompt="You are a resume intelligence assistant. Extract only supported facts.",
    max_seconds=None,
):
    """Generate text locally or through the laptop model service."""
    if model is None:
        model, tokenizer = load_finetuned()
    base = remote_base_url()
    if base or isinstance(model, RemoteModel):
        return _generate_remote(base, prompt, max_new_tokens, system_prompt, max_seconds)

    _require_local_runtime()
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
