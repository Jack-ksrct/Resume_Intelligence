"""Thin HTTP client for the laptop model service used by the cloud UI."""
import json
import os
import urllib.error
import urllib.request

from ..rag.answer_guard import guard_answer
from .finetuned_inference import remote_base_url


def _post(path, payload, timeout):
    base = remote_base_url()
    if not base:
        raise RuntimeError("MODEL_API_URL is not configured")
    token = os.environ.get("MODEL_API_TOKEN", "").strip()
    request = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Model service returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach the model service at {base}: {exc.reason}") from exc


def answer_resume_question(question, resume_text, max_new_tokens=256, max_seconds=90):
    """Retrieve passages and generate an answer on the laptop, return both."""
    body = _post(
        "/answer",
        {
            "question": question,
            "resume_text": resume_text,
            "max_new_tokens": int(max_new_tokens),
            "max_seconds": float(max_seconds),
        },
        timeout=max(60.0, float(max_seconds) + 60.0),
    )
    answer = body.get("answer")
    passages = body.get("passages")
    if not isinstance(answer, str) or not isinstance(passages, list):
        raise RuntimeError("Model service returned an unexpected answer response")
    passage_texts = [str(item) for item in passages]
    return guard_answer(answer, question, passage_texts), passage_texts


def service_health():
    """Return the public health payload, or None when the service is unreachable."""
    base = remote_base_url()
    if not base:
        return None
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError):
        return None
