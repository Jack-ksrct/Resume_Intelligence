"""Compare the current and candidate QLoRA adapters on one frozen held-out sample.

Both adapters receive the same task-balanced test examples, the same shared
task prompts, the same 768-token resume window and the same greedy generation
settings. The preserved test split is read only here; no training or
hyperparameter decision uses these labels.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch

from ..inference.finetuned_inference import generate, load_finetuned
from ..preprocessing.label_cleaner import clean_target
from ..prompting.extraction_tasks import (
    DEFAULT_MAX_RESUME_TOKENS,
    SYSTEM_PROMPT,
    TASK_PROMPTS,
    build_task_prompt,
    split_user_prompt,
)
from .extraction_metrics import field_scores, json_validity_rate

TEST_FILE = Path("datasets/final/test.jsonl")
VALIDATION_FILE = Path("datasets/final_v3/validation.jsonl")
OUTPUT_FILE = Path("evaluation_results/adapter_comparison.json")
TASKS = tuple(TASK_PROMPTS)
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _parse_model_json(text):
    # Per-task metrics pass values that were already parsed once.
    if isinstance(text, (dict, list)):
        return text
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = FENCE.sub("", cleaned).strip()
    try:
        return json.loads(cleaned)
    except (TypeError, json.JSONDecodeError):
        return None


def _balanced_sample(rows, per_task, seed):
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[str(row.get("task", "unknown"))].append((index, row))
    rng = random.Random(seed)
    selected = []
    counts = {}
    for task in sorted(grouped):
        rng.shuffle(grouped[task])
        chosen = grouped[task][:per_task]
        counts[task] = len(chosen)
        selected.extend((task, index, row) for index, row in chosen)
    selected.sort(key=lambda item: (item[0], item[1]))
    return selected, counts


def _prepare_examples(rows, per_task, seed, tokenizer, max_resume_tokens):
    selected, counts = _balanced_sample(rows, per_task, seed)
    examples = []
    for task, index, row in selected:
        user = next(message["content"] for message in row["messages"] if message["role"] == "user")
        reference_text = next(
            message["content"] for message in row["messages"] if message["role"] == "assistant"
        )
        _, resume = split_user_prompt(user)
        prompt = build_task_prompt(
            task, resume, tokenizer=tokenizer, max_resume_tokens=max_resume_tokens
        )
        raw_reference = json.loads(reference_text)
        cleaned_reference, _ = clean_target(task, raw_reference)
        examples.append(
            {
                "id": f"{task}:{index}",
                "task": task,
                "prompt": prompt,
                "raw_reference": raw_reference,
                "reference": cleaned_reference,
                "reference_text": json.dumps(cleaned_reference, ensure_ascii=False, separators=(",", ":")),
            }
        )
    return examples, counts


def _completion_loss(model, tokenizer, prompt, reference_text, max_length=2048):
    prefix = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
    )
    target = tokenizer(reference_text, add_special_tokens=False)["input_ids"] + [
        tokenizer.eos_token_id
    ]
    if len(target) >= max_length:
        return None
    if len(prefix) + len(target) > max_length:
        prefix = prefix[-(max_length - len(target)):]
    ids = torch.tensor([prefix + target], dtype=torch.long, device=model.device)
    labels = ids.clone()
    labels[:, : len(prefix)] = -100
    with torch.inference_mode():
        loss = model(input_ids=ids, labels=labels).loss
    return float(loss) if torch.isfinite(loss) else None


def _metrics(predictions, examples, reference_key):
    parsed = []
    strict_valid = []
    fences = 0
    for prediction in predictions:
        value = _parse_model_json(prediction)
        parsed.append(value if value is not None else prediction)
        strict_valid.append(value is not None)
        if isinstance(prediction, str) and prediction.strip().startswith("```"):
            fences += 1
    references = [example[reference_key] for example in examples]
    return {
        "json_validity": sum(strict_valid) / len(strict_valid) if strict_valid else 0.0,
        "json_validity_after_fence_strip": sum(
            1 for value in parsed if isinstance(value, (dict, list))
        )
        / len(parsed)
        if parsed
        else 0.0,
        "markdown_fenced_responses": fences,
        "metrics": field_scores(parsed, references),
    }


def _per_task_metrics(predictions, examples, reference_key):
    by_task = defaultdict(lambda: {"predictions": [], "examples": []})
    for prediction, example in zip(predictions, examples):
        parsed = _parse_model_json(prediction)
        bucket = by_task[example["task"]]
        bucket["predictions"].append(parsed if parsed is not None else prediction)
        bucket["examples"].append(example)
    return {
        task: {
            "n": len(bucket["examples"]),
            **_metrics(bucket["predictions"], bucket["examples"], reference_key),
        }
        for task, bucket in sorted(by_task.items())
    }


def _training_run_loss(path):
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        return record.get("validation_metrics", {}).get("eval_loss")
    except (OSError, json.JSONDecodeError):
        return None


def _prediction_cache(label, adapter_dir, test_examples, max_new_tokens, seed):
    """Reuse expensive generations only when every input is byte-for-byte identical."""
    signature = hashlib.sha256(
        json.dumps(
            {
                "adapter_dir": str(adapter_dir),
                "max_new_tokens": max_new_tokens,
                "seed": seed,
                "samples": [
                    {"id": example["id"], "prompt": example["prompt"]}
                    for example in test_examples
                ],
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    path = Path("evaluation_results") / f".adapter_comparison_{label}_predictions.json"
    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            predictions = cached.get("predictions")
            if (
                cached.get("signature") == signature
                and isinstance(predictions, list)
                and len(predictions) == len(test_examples)
                and all(isinstance(item, str) for item in predictions)
            ):
                return predictions, path, signature
        except (OSError, json.JSONDecodeError):
            pass
    return None, path, signature


def evaluate_adapter(
    label,
    adapter_dir,
    test_examples,
    validation_examples,
    max_new_tokens,
    seed,
    base_dir,
):
    print(f"Loading {label}: {adapter_dir}", flush=True)
    model, tokenizer = load_finetuned(base_dir=base_dir, adapter_dir=adapter_dir)
    model.eval()
    torch.manual_seed(seed)

    predictions, cache_path, cache_signature = _prediction_cache(
        label, adapter_dir, test_examples, max_new_tokens, seed
    )
    if predictions is not None:
        print(f"{label}: reusing {len(predictions)} cached predictions", flush=True)
    else:
        predictions = []
        for index, example in enumerate(test_examples, start=1):
            prediction = generate(
                example["prompt"],
                model,
                tokenizer,
                max_new_tokens=max_new_tokens,
                system_prompt=SYSTEM_PROMPT,
            )
            predictions.append(prediction)
            print(f"{label} test {index}/{len(test_examples)} · {example['task']}", flush=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {"signature": cache_signature, "predictions": predictions},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    cleaned = _metrics(predictions, test_examples, "reference")
    raw = _metrics(predictions, test_examples, "raw_reference")
    per_task = _per_task_metrics(predictions, test_examples, "reference")

    losses = []
    for index, example in enumerate(validation_examples, start=1):
        loss = _completion_loss(
            model,
            tokenizer,
            example["prompt"],
            example["reference_text"],
        )
        if loss is not None:
            losses.append(loss)
        print(f"{label} validation loss {index}/{len(validation_examples)}", flush=True)
    common_validation_loss = sum(losses) / len(losses) if losses else None

    result = {
        "adapter_dir": adapter_dir,
        "training_run_validation_loss": _training_run_loss(
            "logs/training_results.json"
            if "qlora_adapter_v2" in adapter_dir
            else "logs/training_results_v3.json"
        ),
        "common_validation_loss": common_validation_loss,
        "common_validation_perplexity": math.exp(common_validation_loss)
        if common_validation_loss is not None
        else None,
        "common_validation_n": len(losses),
        "cleaned_reference": cleaned,
        "raw_reference": raw,
        "per_task_cleaned_reference": per_task,
        "records": [
            {
                "id": example["id"],
                "task": example["task"],
                "prediction": prediction,
                "reference": example["reference"],
                "raw_reference": example["raw_reference"],
                "json_valid": _parse_model_json(prediction) is not None,
            }
            for example, prediction in zip(test_examples, predictions)
        ],
    }
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _decision(current, candidate):
    current_f1 = current["cleaned_reference"]["metrics"]["f1"]
    candidate_f1 = candidate["cleaned_reference"]["metrics"]["f1"]
    current_json = current["cleaned_reference"]["json_validity"]
    candidate_json = candidate["cleaned_reference"]["json_validity"]
    current_exact = current["cleaned_reference"]["metrics"]["exact_sample_match"]
    candidate_exact = candidate["cleaned_reference"]["metrics"]["exact_sample_match"]
    current_loss = current.get("common_validation_loss")
    candidate_loss = candidate.get("common_validation_loss")
    deltas = {
        "f1": candidate_f1 - current_f1,
        "json_validity": candidate_json - current_json,
        "exact_sample_match": candidate_exact - current_exact,
        "common_validation_loss": (
            candidate_loss - current_loss
            if candidate_loss is not None and current_loss is not None
            else None
        ),
    }
    # Conservative promotion rule fixed before the test run: require a >=2 point
    # nested-field F1 gain and no material regression in format, exact match or
    # validation loss. A smaller gain is reported as inconclusive.
    material_f1_gain = deltas["f1"] >= 0.02
    no_material_regression = (
        deltas["json_validity"] >= -0.02
        and deltas["exact_sample_match"] >= -0.05
        and (
            deltas["common_validation_loss"] is None
            or deltas["common_validation_loss"] <= 0.05
        )
    )
    return {
        "deltas_candidate_minus_current": deltas,
        "promotion_threshold": {
            "minimum_nested_field_f1_gain": 0.02,
            "maximum_json_validity_drop": 0.02,
            "maximum_exact_match_drop": 0.05,
            "maximum_common_validation_loss_increase": 0.05,
        },
        "promote": bool(material_f1_gain and no_material_regression),
        "status": (
            "promote"
            if material_f1_gain and no_material_regression
            else "inconclusive_or_regression"
        ),
    }


def main(
    per_task=10,
    max_new_tokens=768,
    max_resume_tokens=DEFAULT_MAX_RESUME_TOKENS,
    seed=42,
    current_adapter="models/qlora_adapter_v2",
    candidate_adapter="models/qlora_adapter_v3",
    output_file=OUTPUT_FILE,
):
    from transformers import AutoTokenizer

    test_rows = _read_jsonl(TEST_FILE)
    validation_rows = _read_jsonl(VALIDATION_FILE)
    tokenizer = AutoTokenizer.from_pretrained("models/base/Qwen2.5-1.5B-Instruct")

    test_examples, test_counts = _prepare_examples(
        test_rows, per_task, seed, tokenizer, max_resume_tokens
    )
    validation_examples, validation_counts = _prepare_examples(
        validation_rows, per_task, seed, tokenizer, max_resume_tokens
    )
    config = {
        "test_file": str(TEST_FILE),
        "validation_file": str(VALIDATION_FILE),
        "seed": seed,
        "per_task": per_task,
        "test_n": len(test_examples),
        "test_task_counts": test_counts,
        "validation_n": len(validation_examples),
        "validation_task_counts": validation_counts,
        "test_sample_ids": [example["id"] for example in test_examples],
        "validation_sample_ids": [example["id"] for example in validation_examples],
        "max_new_tokens": max_new_tokens,
        "max_resume_tokens": max_resume_tokens,
        "generation": "greedy: do_sample=False, deterministic; torch.manual_seed(42)",
        "system_prompt": SYSTEM_PROMPT,
        "task_prompts": TASK_PROMPTS,
        "label_cleaning": "src/preprocessing/label_cleaner.py applied identically to references for both adapters",
        "test_references_changed_by_cleaning": sum(
            1 for example in test_examples if example["reference"] != example["raw_reference"]
        ),
        "validation_references_changed_by_cleaning": sum(
            1
            for example in validation_examples
            if example["reference"] != example["raw_reference"]
        ),
        "adapters": {
            "current": current_adapter,
            "candidate": candidate_adapter,
        },
    }
    print(json.dumps(config, indent=2), flush=True)

    results = {}
    for key, adapter in (("current", current_adapter), ("candidate", candidate_adapter)):
        results[key] = evaluate_adapter(
            key,
            adapter,
            test_examples,
            validation_examples,
            max_new_tokens,
            seed,
            "models/base/Qwen2.5-1.5B-Instruct",
        )

    output = {
        "evaluation_config": config,
        "results": results,
        "comparison": _decision(results["current"], results["candidate"]),
    }
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        key: {
            "adapter_dir": value["adapter_dir"],
            "training_run_validation_loss": value["training_run_validation_loss"],
            "common_validation_loss": value["common_validation_loss"],
            "json_validity": value["cleaned_reference"]["json_validity"],
            "precision": value["cleaned_reference"]["metrics"]["precision"],
            "recall": value["cleaned_reference"]["metrics"]["recall"],
            "f1": value["cleaned_reference"]["metrics"]["f1"],
            "exact_sample_match": value["cleaned_reference"]["metrics"]["exact_sample_match"],
            "raw_reference_f1": value["raw_reference"]["metrics"]["f1"],
            "raw_reference_exact": value["raw_reference"]["metrics"]["exact_sample_match"],
        }
        for key, value in results.items()
    }
    print(json.dumps({"summary": summary, "comparison": output["comparison"]}, indent=2))
    print(f"Full comparison saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-task", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--max-resume-tokens", type=int, default=DEFAULT_MAX_RESUME_TOKENS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--current-adapter", default="models/qlora_adapter_v2")
    parser.add_argument("--candidate-adapter", default="models/qlora_adapter_v3")
    parser.add_argument("--output-file", default=str(OUTPUT_FILE))
    args = parser.parse_args()
    main(
        per_task=args.per_task,
        max_new_tokens=args.max_new_tokens,
        max_resume_tokens=args.max_resume_tokens,
        seed=args.seed,
        current_adapter=args.current_adapter,
        candidate_adapter=args.candidate_adapter,
        output_file=args.output_file,
    )
