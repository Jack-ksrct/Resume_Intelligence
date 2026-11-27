"""Run 10 fresh synthetic extraction cases against two QLoRA adapters.

This is a held-out generalization sanity suite, not the earlier 25-case
benchmark. ``models/qlora_adapter_v2_hard`` was continued-trained on the OLD
25 hard cases only; none of these new cases were used to train either adapter.

Every case is generated once per adapter with the shared task prompt, the same
768-token resume window, greedy decoding and a 768-token output cap. The raw
and guarded columns for that adapter are then derived from that same generated
output: raw uses strict JSON parsing plus schema cleanup, guarded uses
``recover_json_object`` and ``guard_prediction``. Pass means exact equality
with the hand-authored, already-cleaned reference.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path

import torch

from ..inference.evidence_guard import guard_prediction, recover_json_object
from ..inference.finetuned_inference import (
    active_adapter_dir,
    generate,
    load_finetuned,
)
from ..preprocessing.label_cleaner import clean_target
from ..prompting.extraction_tasks import (
    DEFAULT_MAX_RESUME_TOKENS,
    SYSTEM_PROMPT,
    build_task_prompt,
)
from .extraction_metrics import field_scores
from .fresh_validation_cases import FRESH_VALIDATION_CASES

OUTPUT_FILE = Path("evaluation_results/fresh_validation_results.json")
REPORT_FILE = Path("evaluation_results/fresh_validation_report.md")
V2_ADAPTER = "models/qlora_adapter_v2"
V2_HARD_ADAPTER = "models/qlora_adapter_v2_hard"

COLUMNS = (
    ("raw_v2", "raw v2", V2_ADAPTER),
    ("guarded_v2", "guarded v2", V2_ADAPTER),
    ("raw_v2_hard", "raw v2-hard", V2_HARD_ADAPTER),
    ("guarded_v2_hard", "guarded v2-hard", V2_HARD_ADAPTER),
)
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_model_json(text):
    """Strict parse used by the raw columns (recovered JSON is not allowed)."""
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = FENCE.sub("", cleaned).strip()
    try:
        return json.loads(cleaned)
    except (TypeError, json.JSONDecodeError):
        return None


def _empty_payload(task):
    if task == "skills":
        return {
            "technical": [], "soft": [], "tools_and_software": [],
            "domain": [], "spoken_languages": [],
        }
    return []


def _canonicalize(task, payload):
    """Apply the shared schema cleaner, then keep only the one task key."""
    cleaned, _ = clean_target(task, {task: payload})
    if not isinstance(cleaned, dict) or task not in cleaned:
        return {task: _empty_payload(task)}
    return {task: cleaned[task]}


def generate_outputs(adapter_dir, cases, max_new_tokens, max_resume_tokens):
    """Generate one raw string per case for a single adapter."""
    model, tokenizer = load_finetuned(adapter_dir=adapter_dir)
    model.eval()
    outputs = {}
    try:
        for case in cases:
            prompt = build_task_prompt(
                case["task"], case["resume"], tokenizer, max_resume_tokens
            )
            outputs[case["id"]] = generate(
                prompt, model, tokenizer,
                max_new_tokens=max_new_tokens, system_prompt=SYSTEM_PROMPT,
            )
            print(
                f"[{adapter_dir}] generated {case['id']}", flush=True
            )
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return outputs


def _score(prediction, expected):
    return field_scores(
        [json.dumps(prediction, ensure_ascii=False)],
        [json.dumps(expected, ensure_ascii=False)],
    )


def _build_report(output):
    summary = output["summary"]
    by_task = output["by_task"]
    lines = [
        "# Fresh validation — 10-case held-out sanity suite",
        "",
        "**Date:** 2026-11-27  ",
        "**Active adapter:** `models/qlora_adapter_v2`  ",
        "**Compared adapter:** `models/qlora_adapter_v2_hard`  ",
        "**Artifacts:** `src/evaluation/fresh_validation_cases.py`, "
        "`src/evaluation/run_fresh_validation.py`, "
        "`evaluation_results/fresh_validation_results.json`",
        "",
        "## Scope",
        "",
        "This is a **10-case fresh sanity suite** (exactly two cases per task) "
        "for generalization after the separate 25-case memorization "
        "demonstration. It is **not** a 25-case benchmark and is not a "
        "replacement for the project's held-out `datasets/final` evaluation.",
        "",
        "The resumes are hand-authored synthetic text, distinct from the old "
        "25 hard cases and not derived from `datasets/final`. "
        "`models/qlora_adapter_v2_hard` was trained on the OLD 25 cases only; "
        "none of these 10 cases were used for training either adapter.",
        "",
        "## Definition of pass",
        "",
        "A column passes a case only when its prediction exactly equals the "
        "hand-authored cleaned reference. Both models use the shared prompts "
        "from `src/prompting/extraction_tasks.py`, the same 768-token resume "
        "window, greedy generation and a 768-token output cap. Each adapter "
        "generates one output per case; the raw and guarded columns for that "
        "adapter are derived from that same output.",
        "",
        "- **Raw:** strict JSON parse + `label_cleaner` schema cleanup, no guard.",
        "- **Guarded:** `recover_json_object` + `guard_prediction` + "
        "`label_cleaner` schema cleanup.",
        "",
        "## Summary",
        "",
        "| Column | Exact passes | Rate |",
        "|---|---:|---:|",
    ]
    for key, label, _ in COLUMNS:
        lines.append(
            f"| {label} | {summary[key]} / {summary['total']} | "
            f"{summary[key] / summary['total']:.0%} |"
        )
    lines += [
        "",
        "| Task | n | raw v2 | guarded v2 | raw v2-hard | guarded v2-hard |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task in sorted(by_task):
        stat = by_task[task]
        lines.append(
            f"| `{task}` | {stat['n']} | {stat['raw_v2']} | "
            f"{stat['guarded_v2']} | {stat['raw_v2_hard']} | "
            f"{stat['guarded_v2_hard']} |"
        )
    lines += [
        "",
        "## Per-case results",
        "",
        "| Case | Task | raw v2 | guarded v2 | raw v2-hard | guarded v2-hard |",
        "|---|---|---|---|---|---|",
    ]
    for record in output["records"]:
        cells = [
            "PASS" if record[key] else "FAIL"
            for key, _, _ in COLUMNS
        ]
        lines.append(
            f"| `{record['id']}` | `{record['task']}` | "
            + " | ".join(cells)
            + " |"
        )
    lines += ["", "## Failures", ""]
    any_failure = False
    for key, label, _ in COLUMNS:
        failed = [r["id"] for r in output["records"] if not r[key]]
        if failed:
            any_failure = True
            lines.append(
                f"- **{label}:** {', '.join('`' + item + '`' for item in failed)}"
            )
    if not any_failure:
        lines.append("- None. All four columns pass all 10 cases.")
    lines += [
        "",
        "## Interpretation",
        "",
        "Raw adapter results test the model alone. Guarded results test the "
        "full inference path used by the application; the guard reconstructs "
        "facts explicitly stated in recognized resume sections and cleans "
        "them deterministically. A guarded pass is therefore evidence about "
        "the guarded system's robustness on these formats, not proof that the "
        "raw adapter learned the cases.",
        "",
        "If any guarded case fails, it is reported above without tuning the "
        "guard or these cases to make it pass. No model weights, adapter "
        "pointer, training data or earlier evaluation artifact were modified.",
        "",
        "## Reproduce",
        "",
        "```powershell",
        "python -m src.evaluation.run_fresh_validation",
        "```",
        "",
    ]
    return "\n".join(lines)


def run(output_file=OUTPUT_FILE, report_file=REPORT_FILE,
        max_new_tokens=768, max_resume_tokens=DEFAULT_MAX_RESUME_TOKENS):
    cases = FRESH_VALIDATION_CASES
    outputs = {}
    for adapter_dir in (V2_ADAPTER, V2_HARD_ADAPTER):
        outputs[adapter_dir] = generate_outputs(
            adapter_dir, cases, max_new_tokens, max_resume_tokens
        )

    records = []
    for case in cases:
        task = case["task"]
        expected = case["expected"]
        record = {
            "id": case["id"],
            "task": task,
            "focus": case["focus"],
            "expected": expected,
        }
        model_details = {}
        for adapter_dir in (V2_ADAPTER, V2_HARD_ADAPTER):
            raw = outputs[adapter_dir][case["id"]]
            strict_parsed = parse_model_json(raw)
            recovered = recover_json_object(raw)
            raw_prediction = _canonicalize(task, strict_parsed)
            guarded_prediction = guard_prediction(task, recovered, case["resume"])
            model_details[adapter_dir] = {
                "raw_model_output": raw,
                "json_valid": strict_parsed is not None,
                "raw_prediction_canonical": raw_prediction,
                "guarded_prediction": guarded_prediction,
                "raw_field_scores": _score(raw_prediction, expected),
                "guarded_field_scores": _score(guarded_prediction, expected),
            }
        # Map the four reported columns explicitly; both raw/guarded views of a
        # given adapter come from that adapter's single generated string.
        for key, _, adapter_dir in COLUMNS:
            details = model_details[adapter_dir]
            prediction = (
                details["raw_prediction_canonical"]
                if key.startswith("raw_")
                else details["guarded_prediction"]
            )
            record[key] = prediction == expected
        record["models"] = model_details
        print(
            f"{case['id']:19} "
            + " ".join(
                f"{label}={'PASS' if record[key] else 'FAIL'}"
                for key, label, _ in COLUMNS
            ),
            flush=True,
        )
        records.append(record)

    summary = {"total": len(records)}
    for key, _, _ in COLUMNS:
        summary[key] = sum(record[key] for record in records)
    summary["json_valid_v2"] = sum(
        record["models"][V2_ADAPTER]["json_valid"] for record in records
    )
    summary["json_valid_v2_hard"] = sum(
        record["models"][V2_HARD_ADAPTER]["json_valid"] for record in records
    )

    by_task = {}
    for task in sorted({record["task"] for record in records}):
        group = [record for record in records if record["task"] == task]
        by_task[task] = {
            "n": len(group),
            **{
                key: sum(record[key] for record in group)
                for key, _, _ in COLUMNS
            },
        }

    output = {
        "suite": "10-case fresh held-out sanity suite",
        "note": (
            "Not the 25-case hard benchmark. v2-hard was trained only on the "
            "old 25 cases; none of these cases were used for training."
        ),
        "pass_definition": (
            "Prediction exactly equals the hand-authored cleaned reference."
        ),
        "raw_definition": (
            "Strict JSON parse of the generated output, then label_cleaner "
            "schema cleanup; no evidence guard."
        ),
        "guarded_definition": (
            "recover_json_object plus guard_prediction plus label_cleaner; "
            "derived from the same generated output as the raw column."
        ),
        "generation": {
            "system_prompt": SYSTEM_PROMPT,
            "max_new_tokens": max_new_tokens,
            "max_resume_tokens": max_resume_tokens,
            "do_sample": False,
            "adapters": {
                "v2": V2_ADAPTER,
                "v2_hard": V2_HARD_ADAPTER,
            },
            "active_adapter": active_adapter_dir(),
        },
        "columns": [
            {"key": key, "label": label, "adapter": adapter}
            for key, label, adapter in COLUMNS
        ],
        "summary": summary,
        "by_task": by_task,
        "records": records,
    }

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_file = Path(report_file)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(_build_report(output), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved {output_file}")
    print(f"Saved {report_file}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-file", default=str(OUTPUT_FILE))
    parser.add_argument("--report-file", default=str(REPORT_FILE))
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument(
        "--max-resume-tokens", type=int, default=DEFAULT_MAX_RESUME_TOKENS
    )
    args = parser.parse_args()
    run(args.output_file, args.report_file, args.max_new_tokens,
        args.max_resume_tokens)
