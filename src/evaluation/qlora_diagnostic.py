"""Evaluate the existing QLoRA adapter on a reproducible task-balanced test sample."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ..inference.finetuned_inference import generate, load_finetuned
from ..prompting.extraction_tasks import (
    DEFAULT_MAX_RESUME_TOKENS,
    SYSTEM_PROMPT,
    build_task_prompt,
    split_user_prompt,
)
from .extraction_metrics import field_scores, json_validity_rate


def evaluate(per_task=5, max_new_tokens=768, adapter_dir="models/qlora_adapter_v2", output_name="qlora_v2_task_aligned_diagnostic.json", max_resume_tokens=DEFAULT_MAX_RESUME_TOKENS):
    test_path = Path("datasets/final/test.jsonl")
    # Iterate physical JSONL lines; str.splitlines() also splits on Unicode
    # separators that can legitimately occur inside a resume string.
    with test_path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    tasks = defaultdict(list)
    for row in rows:
        tasks[str(row.get("task", "unknown"))].append(row)
    rng = random.Random(42)
    selected = []
    for task in sorted(tasks):
        rng.shuffle(tasks[task])
        selected.extend(tasks[task][:per_task])
    if not selected:
        raise RuntimeError("No held-out test records were selected")

    model, tokenizer = load_finetuned(adapter_dir=adapter_dir)
    predictions, references, records = [], [], []
    for index, row in enumerate(selected, start=1):
        user = next(message["content"] for message in row["messages"] if message["role"] == "user")
        reference = next(message["content"] for message in row["messages"] if message["role"] == "assistant")
        _, resume = split_user_prompt(user)
        prompt = build_task_prompt(row.get("task", "skills"), resume, tokenizer=tokenizer,
                                   max_resume_tokens=max_resume_tokens)
        prediction = generate(prompt, model, tokenizer, max_new_tokens=max_new_tokens,
                              system_prompt=SYSTEM_PROMPT)
        predictions.append(prediction)
        references.append(reference)
        try:
            json.loads(prediction)
            valid = True
        except (TypeError, json.JSONDecodeError):
            valid = False
        records.append({"task": row.get("task", "unknown"), "json_valid": valid,
                        "prediction": prediction, "reference": reference})
        print(f"{row.get('task', 'unknown')} {index}/{len(selected)} · JSON {'valid' if valid else 'invalid'}", flush=True)

    results = {
        "system": "qlora",
        "n": len(selected),
        "task_counts": {task: min(per_task, len(values)) for task, values in sorted(tasks.items())},
        "max_new_tokens": max_new_tokens,
        "max_resume_tokens": max_resume_tokens,
        "adapter_dir": adapter_dir,
        "seed": 42,
        "json_validity": json_validity_rate(predictions),
        "metrics": field_scores(predictions, references),
        "records": records,
    }
    out = Path("evaluation_results") / output_name
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "records"}, indent=2))
    print(f"Full predictions saved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-task", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--adapter-dir", default="models/qlora_adapter_v2")
    parser.add_argument("--output-name", default="qlora_v2_task_aligned_diagnostic.json")
    parser.add_argument("--max-resume-tokens", type=int, default=DEFAULT_MAX_RESUME_TOKENS)
    args = parser.parse_args()
    evaluate(per_task=args.per_task, max_new_tokens=args.max_new_tokens,
             adapter_dir=args.adapter_dir, output_name=args.output_name,
             max_resume_tokens=args.max_resume_tokens)
