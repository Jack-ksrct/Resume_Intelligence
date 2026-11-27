"""Build the v3 extraction training set from the existing train/validation splits.

This step deliberately reads only datasets/final/train.jsonl and
datasets/final/validation.jsonl. The preserved test split is never read or
modified here; it is used once by the final adapter comparison.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from ..prompting.extraction_tasks import (
    DEFAULT_MAX_RESUME_TOKENS,
    SYSTEM_PROMPT,
    build_task_prompt,
    split_user_prompt,
)
from .label_cleaner import blank_audit, clean_target

SOURCE_DIR = Path("datasets/final")
OUTPUT_DIR = Path("datasets/final_v3")
REPORT_PATH = Path("datasets/processed/v3_build_report.json")


def _read_split(split):
    path = SOURCE_DIR / f"{split}.jsonl"
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _token_len(text, tokenizer):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def build(max_resume_tokens=DEFAULT_MAX_RESUME_TOKENS, report_path=REPORT_PATH):
    tokenizer = AutoTokenizer.from_pretrained("models/base/Qwen2.5-1.5B-Instruct")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "source_dir": str(SOURCE_DIR),
        "output_dir": str(OUTPUT_DIR),
        "max_resume_tokens": max_resume_tokens,
        "system_prompt": SYSTEM_PROMPT,
        "test_split_read": False,
        "splits": {},
        "label_cleanup": {},
    }
    for split in ("train", "validation"):
        rows = _read_split(split)
        output = []
        seen = set()
        audit = blank_audit()
        tasks = Counter()
        changed_targets = 0
        resume_before, resume_after, response_tokens, prompt_tokens = [], [], [], []
        for row in rows:
            messages = row["messages"]
            user = next(message["content"] for message in messages if message["role"] == "user")
            assistant = next(message["content"] for message in messages if message["role"] == "assistant")
            task = str(row.get("task") or "")
            if task not in {"skills", "education", "work_experience", "projects", "certifications"}:
                continue
            _, resume = split_user_prompt(user)
            raw_target = json.loads(assistant)
            cleaned_target, stats = clean_target(task, raw_target)
            audit.update(stats)
            audit["targets_cleaned"] += 1
            if cleaned_target != raw_target:
                changed_targets += 1
            prompt = build_task_prompt(task, resume, tokenizer=tokenizer, max_resume_tokens=max_resume_tokens)
            target_text = json.dumps(cleaned_target, ensure_ascii=False, separators=(",", ":"))
            example = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": target_text},
                ],
                "task": task,
                "category": row.get("category"),
            }
            signature = hashlib.sha256(
                json.dumps(example, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if signature in seen:
                audit["duplicate_values_removed"] += 1
                continue
            seen.add(signature)
            output.append(example)
            tasks[task] += 1
            resume_before.append(_token_len(resume, tokenizer))
            resume_after.append(_token_len(prompt.split("RESUME:\n", 1)[-1], tokenizer))
            response_tokens.append(_token_len(target_text, tokenizer))
            prompt_tokens.append(_token_len(prompt, tokenizer))

        path = OUTPUT_DIR / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(example, ensure_ascii=False) + "\n" for example in output),
            encoding="utf-8",
        )

        def summary(values):
            if not values:
                return {}
            ordered = sorted(values)
            return {
                "mean": round(sum(values) / len(values), 1),
                "median": ordered[len(ordered) // 2],
                "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
                "max": ordered[-1],
            }

        report["splits"][split] = {
            "input_rows": len(rows),
            "output_rows": len(output),
            "tasks": dict(sorted(tasks.items())),
            "targets_changed": changed_targets,
            "resume_tokens_before": summary(resume_before),
            "resume_tokens_after": summary(resume_after),
            "response_tokens": summary(response_tokens),
            "prompt_tokens": summary(prompt_tokens),
        }
        report["label_cleanup"][split] = dict(sorted(audit.items()))

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    build()
