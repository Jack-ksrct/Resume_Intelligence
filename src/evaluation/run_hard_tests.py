"""Run the 25 hard synthetic extraction cases against the active adapter.

Pass is strict: the cleaned prediction must exactly equal the hand-authored
cleaned reference. Generation uses the same shared prompts, 768-token resume
window and greedy decoding as the main evaluation harness.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from ..inference.evidence_guard import guard_prediction, recover_json_object
from ..inference.finetuned_inference import active_adapter_dir, generate, load_finetuned
from ..preprocessing.label_cleaner import clean_target
from ..prompting.extraction_tasks import (
    DEFAULT_MAX_RESUME_TOKENS,
    SYSTEM_PROMPT,
    build_task_prompt,
)
from .extraction_metrics import field_scores
from .hard_cases import HARD_CASES

OUTPUT_FILE = Path("evaluation_results/hard_test_results.json")
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_model_json(text):
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = FENCE.sub("", cleaned).strip()
    try:
        return json.loads(cleaned)
    except (TypeError, json.JSONDecodeError):
        return None


def _canonicalize(task, payload, case):
    """Apply the same target cleanup used for references, then enforce shape."""
    cleaned, _ = clean_target(task, payload)
    if not isinstance(cleaned, dict) or task not in cleaned:
        return {task: [] if task != "skills" else {
            "technical": [], "soft": [], "tools_and_software": [],
            "domain": [], "spoken_languages": [],
        }}
    # A hard case has exactly one task key. Extra keys are never supported.
    return {task: cleaned[task]}


def run(adapter_dir=None, output_file=OUTPUT_FILE, max_new_tokens=768,
        max_resume_tokens=DEFAULT_MAX_RESUME_TOKENS):
    model, tokenizer = load_finetuned(adapter_dir=adapter_dir)
    model.eval()
    records = []
    for case in HARD_CASES:
        prompt = build_task_prompt(
            case["task"], case["resume"], tokenizer, max_resume_tokens
        )
        raw = generate(
            prompt, model, tokenizer,
            max_new_tokens=max_new_tokens, system_prompt=SYSTEM_PROMPT,
        )
        strict_parsed = parse_model_json(raw)
        recovered = recover_json_object(raw)
        raw_prediction = _canonicalize(case["task"], strict_parsed, case)
        prediction = guard_prediction(case["task"], recovered, case["resume"])
        expected = case["expected"]
        raw_score = field_scores(
            [json.dumps(raw_prediction, ensure_ascii=False)],
            [json.dumps(expected, ensure_ascii=False)],
        )
        score = field_scores(
            [json.dumps(prediction, ensure_ascii=False)],
            [json.dumps(expected, ensure_ascii=False)],
        )
        records.append({
            "id": case["id"],
            "task": case["task"],
            "focus": case["focus"],
            "passed": prediction == expected,
            "raw_passed": raw_prediction == expected,
            "json_valid": strict_parsed is not None,
            "prediction": prediction,
            "raw_prediction_canonical": raw_prediction,
            "expected": expected,
            "raw_model_output": raw,
            "field_scores": score,
            "raw_field_scores": raw_score,
        })
        print(
            f"{case['id']:17} guarded={'PASS' if prediction == expected else 'FAIL'} "
            f"raw={'PASS' if raw_prediction == expected else 'FAIL'} "
            f"f1={score['f1']:.3f}",
            flush=True,
        )

    by_task = {}
    for task in sorted({r["task"] for r in records}):
        group = [r for r in records if r["task"] == task]
        by_task[task] = {
            "n": len(group),
            "passed": sum(r["passed"] for r in group),
            "raw_passed": sum(r["raw_passed"] for r in group),
            "json_valid": sum(r["json_valid"] for r in group) / len(group),
            "f1": sum(r["field_scores"]["f1"] for r in group) / len(group),
            "raw_f1": sum(r["raw_field_scores"]["f1"] for r in group) / len(group),
        }
    output = {
        "suite": "25 hard synthetic extraction cases",
        "pass_definition": "guarded cleaned prediction exactly equals hand-authored cleaned reference",
        "raw_model_definition": "strict JSON parse, schema cleanup, no evidence guard",
        "guarded_definition": "model output is recovered, then evidence_guard.guard_prediction enforces explicit resume facts",
        "generation": {
            "system_prompt": SYSTEM_PROMPT,
            "max_new_tokens": max_new_tokens,
            "max_resume_tokens": max_resume_tokens,
            "do_sample": False,
        },
        "adapter_dir": adapter_dir or active_adapter_dir(),
        "summary": {
            "total": len(records),
            "passed": sum(r["passed"] for r in records),
            "failed": sum(not r["passed"] for r in records),
            "raw_passed": sum(r["raw_passed"] for r in records),
            "json_valid_rate": sum(r["json_valid"] for r in records) / len(records),
            "mean_f1": sum(r["field_scores"]["f1"] for r in records) / len(records),
            "raw_mean_f1": sum(r["raw_field_scores"]["f1"] for r in records) / len(records),
            "exact_sample_match": sum(r["passed"] for r in records) / len(records),
            "raw_exact_sample_match": sum(r["raw_passed"] for r in records) / len(records),
        },
        "by_task": by_task,
        "records": records,
    }
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(output["summary"], indent=2))
    print(f"Saved {output_file}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--output-file", default=str(OUTPUT_FILE))
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--max-resume-tokens", type=int, default=DEFAULT_MAX_RESUME_TOKENS)
    args = parser.parse_args()
    run(args.adapter, args.output_file, args.max_new_tokens, args.max_resume_tokens)
