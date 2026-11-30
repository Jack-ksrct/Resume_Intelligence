"""Task-aligned, evidence-guarded profile extraction for the resume QLoRA model."""
import json
import re

from ..prompting.extraction_tasks import (
    DEFAULT_MAX_RESUME_TOKENS,
    SYSTEM_PROMPT,
    TASK_ORDER,
    build_task_prompt,
)
from .evidence_guard import guard_prediction, recover_json_object
from .finetuned_inference import generate


def _parse_json_object(text):
    """Parse a model JSON response, tolerating a surrounding Markdown fence."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def analyze_resume(
    text,
    model,
    tokenizer,
    progress=None,
    max_new_tokens=768,
    max_resume_tokens=DEFAULT_MAX_RESUME_TOKENS,
    max_seconds=None,
):
    """Run the five task prompts used during fine-tuning and merge their JSON fields.

    Prompt text and resume-token budgeting are shared with training and evaluation,
    so the application cannot silently drift to a different task or context size.
    """
    profile = {}
    errors = []
    for index, task in enumerate(TASK_ORDER, start=1):
        prompt = build_task_prompt(
            task,
            text,
            tokenizer=tokenizer,
            max_resume_tokens=max_resume_tokens,
        )
        answer = generate(
            prompt,
            model,
            tokenizer,
            max_new_tokens=max_new_tokens,
            system_prompt=SYSTEM_PROMPT,
            max_seconds=max_seconds,
        )
        strict = _parse_json_object(answer)
        recovered = strict if strict is not None else recover_json_object(answer)
        if recovered is None:
            errors.append(task)
        profile.update(guard_prediction(task, recovered, text))
        if progress:
            progress(index, len(TASK_ORDER), task)
    return profile, errors
