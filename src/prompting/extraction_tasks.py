"""Shared task prompts and resume-context budgeting for QLoRA extraction.

Training, evaluation and the application all import this module so that a task
uses the same instruction, system prompt and resume-token budget everywhere.
Keeping these definitions in one place prevents train/inference prompt drift.
"""
from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a resume intelligence assistant. Extract only information supported by the provided text. "
    "Never invent missing information. Return valid JSON only."
)

# The output shapes mirror the cleaned labels (see src/preprocessing/label_cleaner.py).
# Long instructions are avoided deliberately: the 1.5B model benefits more from a
# clear shape and a larger real-resume window than from extra prose.
TASK_PROMPTS = {
    "skills": (
        'Extract only explicitly stated skills from this resume. Return JSON exactly as '
        '{"skills":{"technical":[...],"soft":[...],"tools_and_software":[...],"domain":[...],'
        '"spoken_languages":[{"language":...,"proficiency":...}]}}. '
        "Use empty lists when absent and null proficiency when unknown. Return valid JSON only."
    ),
    "education": (
        "Extract only education entries from this resume. Return JSON exactly as "
        '{"education":[{"institution":...,"degree":...,"field_of_study":...,"location":...,'
        '"start_date":...,"end_date":...,"graduation_date":...,"gpa":...,"honors":[...]}]}. '
        "Use null or [] when absent. Return valid JSON only."
    ),
    "work_experience": (
        "Extract only work experience entries from this resume. Return JSON exactly as "
        '{"work_experience":[{"job_title":...,"company":...,"location":...,"employment_type":...,'
        '"start_date":...,"end_date":...,"is_current":...,"description":...,'
        '"responsibilities":[...],"achievements":[...],"skills_used":[...]}]}. '
        "Use null or [] when absent. Return valid JSON only."
    ),
    "projects": (
        "Extract only project entries from this resume. Return JSON exactly as "
        '{"projects":[{"name":...,"role":...,"description":...,"technologies":[...],'
        '"start_date":...,"end_date":...,"url":...}]}. '
        "Use null or [] when absent. Return valid JSON only."
    ),
    "certifications": (
        "Extract only certification entries from this resume. Return JSON exactly as "
        '{"certifications":[{"name":...,"type":...,"issuer":...,"issue_date":...,"expiry_date":...,'
        '"credential_id":...,"description":...}]}. '
        "Use null when absent. Return valid JSON only."
    ),
}

TASK_ORDER = ("skills", "education", "work_experience", "projects", "certifications")
DEFAULT_MAX_RESUME_TOKENS = 768


def truncate_resume(text: str, tokenizer, max_resume_tokens: int | None = DEFAULT_MAX_RESUME_TOKENS) -> str:
    """Keep a deterministic head+tail window of a resume, measured in tokens.

    Resumes are often longer than the training budget. A 50/50 head+tail window
    preserves identifying/profile content at the top and recent roles at the
    bottom, while giving every task the same context size. If no tokenizer or
    budget is supplied the text is returned unchanged.
    """
    if not text or tokenizer is None or not max_resume_tokens or max_resume_tokens <= 0:
        return text or ""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_resume_tokens:
        return text
    head = max_resume_tokens // 2
    tail = max_resume_tokens - head
    kept = ids[:head] + (ids[-tail:] if tail else [])
    return tokenizer.decode(kept, skip_special_tokens=True).strip()


def build_task_prompt(
    task: str,
    resume: str,
    tokenizer=None,
    max_resume_tokens: int | None = DEFAULT_MAX_RESUME_TOKENS,
) -> str:
    """Build the exact user prompt used for training and inference."""
    if task not in TASK_PROMPTS:
        raise KeyError(f"Unknown extraction task: {task}")
    context = truncate_resume(resume, tokenizer, max_resume_tokens)
    return f"{TASK_PROMPTS[task]}\n\nRESUME:\n{context}"


def split_user_prompt(user_content: str) -> tuple[str, str]:
    """Recover the task prompt prefix and resume text from a stored JSONL user turn."""
    marker = "RESUME:\n"
    if marker not in user_content:
        return "", user_content
    prefix, resume = user_content.split(marker, 1)
    return prefix, resume
