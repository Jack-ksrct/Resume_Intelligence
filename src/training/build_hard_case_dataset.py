"""Build SFT JSONL from the 25 hand-authored hard cases.

This file is deliberately separate from the preserved train/validation/test
splits. Fine-tuning on it makes the hard-case suite a memorization check, not
a held-out benchmark.
"""
import json
from pathlib import Path

from ..evaluation.hard_cases import HARD_CASES
from ..prompting.extraction_tasks import SYSTEM_PROMPT, build_task_prompt

OUT_DIR = Path("datasets/hard_cases")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in HARD_CASES:
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_task_prompt(case["task"], case["resume"]),
                    },
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            case["expected"], ensure_ascii=False, separators=(",", ":")
                        ),
                    },
                ],
                "task": case["task"],
                "category": "hard_synthetic",
            }
        )
    for name in ("train.jsonl", "validation.jsonl"):
        path = OUT_DIR / name
        path.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )
        print(f"{path}: {len(rows)} rows")


if __name__ == "__main__":
    main()
