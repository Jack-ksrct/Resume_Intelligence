"""Render the adapter comparison JSON into a concise Markdown report."""
from __future__ import annotations

import json
from pathlib import Path

COMPARISON = Path("evaluation_results/adapter_comparison.json")
V3_BUILD = Path("datasets/processed/v3_build_report.json")
V2_TRAINING = Path("logs/training_results.json")
V3_TRAINING = Path("logs/training_results_v3.json")
OUTPUT = Path("evaluation_results/adapter_comparison.md")


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def main():
    comparison = _read(COMPARISON)
    if not comparison:
        raise FileNotFoundError(f"Missing comparison artifact: {COMPARISON}")
    config = comparison["evaluation_config"]
    results = comparison["results"]
    decision = comparison["comparison"]
    build = _read(V3_BUILD)
    v2_training = _read(V2_TRAINING)
    v3_training = _read(V3_TRAINING)

    rows = []
    for key, label in (("current", "Original (v2)"), ("candidate", "Cleaned/context-aligned (v3)")):
        item = results[key]
        cleaned = item["cleaned_reference"]
        metrics = cleaned["metrics"]
        raw = item["raw_reference"]["metrics"]
        rows.append(
            "| {label} | {n} | {jsonv} | {p} | {r} | {f1} | {exact} | {rawf1} | {loss} |".format(
                label=label,
                n=config["test_n"],
                jsonv=_pct(cleaned["json_validity"]),
                p=_pct(metrics["precision"]),
                r=_pct(metrics["recall"]),
                f1=_pct(metrics["f1"]),
                exact=_pct(metrics["exact_sample_match"]),
                rawf1=_pct(raw["f1"]),
                loss=_num(item.get("common_validation_loss"), 4),
            )
        )

    per_task_lines = []
    for key, label in (("current", "v2"), ("candidate", "v3")):
        per_task_lines.append(f"\n**{label} per-task (cleaned references)**\n")
        per_task_lines.append("| Task | n | JSON validity | Precision | Recall | F1 | Exact response |")
        per_task_lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for task, item in results[key]["per_task_cleaned_reference"].items():
            metrics = item["metrics"]
            per_task_lines.append(
                f"| {task} | {item['n']} | {_pct(item['json_validity'])} | "
                f"{_pct(metrics['precision'])} | {_pct(metrics['recall'])} | "
                f"{_pct(metrics['f1'])} | {_pct(metrics['exact_sample_match'])} |"
            )

    deltas = decision["deltas_candidate_minus_current"]
    loss_delta = deltas.get("common_validation_loss")
    loss_delta_text = "n/a" if loss_delta is None else f"{loss_delta:+.4f}"
    status = "PROMOTED" if decision["promote"] else "NOT PROMOTED (current adapter kept)"
    counts = ", ".join(f"{task} {count}" for task, count in sorted(config["test_task_counts"].items()))
    v3_hyper = v3_training.get("hyperparameters", {})
    v2_hyper = v2_training.get("hyperparameters", {})
    task_table = chr(10).join(per_task_lines)
    metrics_table = chr(10).join(rows)

    text = f"""# Adapter comparison: task-balanced held-out extraction

## Decision

**{status}.**

The promotion rule was fixed before the test run: a candidate needs at least a
2.0 percentage-point nested-field F1 gain, no more than a 2.0-point JSON-validity
drop, no more than a 5.0-point exact-response drop, and no more than a 0.05
increase in common validation loss.

| Delta (v3 minus v2) | Measured |
|---|---:|
| Nested-field F1 | {deltas['f1'] * 100:+.1f} points |
| JSON validity | {deltas['json_validity'] * 100:+.1f} points |
| Exact response match | {deltas['exact_sample_match'] * 100:+.1f} points |
| Common validation loss | {'n/a' if loss_delta is None else f'{loss_delta:+.4f}'} |

## Same-sample results

Both adapters used the same {config['test_n']} held-out test examples
({counts}), the same task prompts, the same {config['max_resume_tokens']}-token
resume window, greedy generation with a {config['max_new_tokens']}-token output
cap, and seed {config['seed']}.

| Adapter | n | JSON validity | Precision | Recall | Nested-field F1 | Exact response | Raw-reference F1 | Common validation loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Cleaned-reference metrics are the primary comparison because the v3 training
targets were schema-cleaned and the same deterministic cleaner
(`src/preprocessing/label_cleaner.py`) was applied to both adapters'
references. Raw-reference metrics are shown for transparency. Exact-response
matching is brittle and should not be read as semantic accuracy.

{chr(10).join(per_task_lines)}

## Validation loss

| Adapter | Training-run validation loss | Common validation loss (same cleaned validation sample) |
|---|---:|---:|
| v2 | {_num(results['current'].get('training_run_validation_loss'), 4)} | {_num(results['current'].get('common_validation_loss'), 4)} |
| v3 | {_num(results['candidate'].get('training_run_validation_loss'), 4)} | {_num(results['candidate'].get('common_validation_loss'), 4)} |

Common validation loss was computed on {results['current'].get('common_validation_n', 0)}
examples from `datasets/final_v3/validation.jsonl` with the same prompts and
context budget. It is a language-modelling loss over reference response tokens,
not an extraction score.

## Exact configuration

### Evaluation

- Test file: `{config['test_file']}` (preserved; not used for training or tuning).
- Validation file: `{config['validation_file']}`.
- Sampling: deterministic task-balanced, seed `{config['seed']}`, {config['per_task']} examples per task.
- Sample size: {config['test_n']} test examples; {config['validation_n']} validation examples.
- Task counts: {counts}.
- Resume context: `{config['max_resume_tokens']}` tokens, head+tail window.
- Generation: {config['generation']}.
- Output cap: `{config['max_new_tokens']}` new tokens.
- System prompt: `{config['system_prompt']}`
- Task prompts: shared `src/prompting/extraction_tasks.py` definitions (recorded verbatim in the JSON artifact).
- References changed by deterministic cleaning in this sample: test {config['test_references_changed_by_cleaning']}/{config['test_n']}, validation {config['validation_references_changed_by_cleaning']}/{config['validation_n']}.

### Training

- v2: {v2_training.get('training_examples', 'n/a')} train / {v2_training.get('validation_examples', 'n/a')} validation examples; max sequence {v2_hyper.get('max_seq_length', 'n/a')}; {v2_hyper.get('epochs', 'n/a')} epochs; adapter `{results['current']['adapter_dir']}`.
- v3: {v3_training.get('training_examples', 'n/a')} train / {v3_training.get('validation_examples', 'n/a')} validation examples; max sequence {v3_hyper.get('max_seq_length', 'n/a')}; {v3_hyper.get('epochs', 'n/a')} epochs; resume window {v3_hyper.get('max_resume_tokens', 'n/a')} tokens; seed {v3_hyper.get('seed', 'n/a')}; LoRA r={v3_hyper.get('lora_r', 'n/a')}, alpha={v3_hyper.get('lora_alpha', 'n/a')}, dropout={v3_hyper.get('lora_dropout', 'n/a')}; adapter `{results['candidate']['adapter_dir']}`.
- v3 data source: `datasets/final_v3/train.jsonl` and `validation.jsonl`, built only from `datasets/final/train.jsonl` and `datasets/final/validation.jsonl`.
- v3 label cleaning: {build.get('splits', {}).get('train', {}).get('targets_changed', 'n/a')} of {build.get('splits', {}).get('train', {}).get('input_rows', 'n/a')} training targets changed by deterministic cleanup; {build.get('label_cleanup', {}).get('train', {}).get('is_current_repaired', 'n/a')} `is_current` repairs, {build.get('label_cleanup', {}).get('train', {}).get('duplicate_values_removed', 'n/a')} duplicate list values removed, {build.get('label_cleanup', {}).get('train', {}).get('cert_types_canonicalized', 'n/a')} certificate-type values canonicalized.
- The v3 adapter is separate at `{results['candidate']['adapter_dir']}`; the v2 adapter was not overwritten.

## Why the candidate was built

- In the original data, 87% of resumes exceeded the roughly 440-token *nominal*
  room; because the trainer derived that room from the full rendered assistant
  response, the effective training resume window was typically about 260
  tokens. Inference supplied the full resume (median about 950 tokens), so the
  model trained on much less context than it used at answer time.
- v3 uses one shared prompt/context module for training, evaluation and the app,
  and a fixed 768-token resume window.
- v3 also canonicalizes deterministic label issues: exact-placeholder values,
  duplicate list entries, conflicting `is_current` flags, month-only date
  fragments, and controlled-value spelling variants.

## Limitations

- The test sample is small ({config['test_n']} examples, {config['per_task']} per task) and
  is a single deterministic draw (seed {config['seed']}). It cannot establish
  population accuracy, per-task reliability or statistical significance.
- Exact-response match is especially brittle. Nested-field precision/recall/F1
  also depend on the canonical schema and on upstream label quality.
- The v3 training targets were cleaned with rules chosen from train/validation
  evidence, not from test labels. Test references were cleaned only for scoring,
  identically for both adapters.
- No human review of extracted fields was performed. These results do not
  justify hiring, rejection or high-stakes candidate decisions.
"""
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
