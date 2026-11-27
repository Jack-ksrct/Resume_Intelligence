# Hard-case suite — 25 synthetic extraction tests

**Date:** 2026-11-27  
**Active adapter:** `models/qlora_adapter_v2`  
**Artifacts:** `src/evaluation/hard_cases.py`, `src/evaluation/run_hard_tests.py`, `evaluation_results/hard_test_results.json`

## What was tested

25 hand-authored synthetic resumes, five per task:

| Task | Hard conditions |
|---|---|
| `skills` | duplicate/case variants, redactions, prose-only statements, missing tools, prompt injection in resume text |
| `education` | multiple degrees, `Present`, bare-month dates, all-placeholder entries, mixed formats, distractor locations |
| `work_experience` | conflicting `is_current`, contractor/course canonicalization, two roles at one employer, missing dates, no-employment cases |
| `projects` | duplicate technologies, `Ongoing`, award distractors, sparse entries, empty sections |
| `certifications` | long names, license vs certification, training-course canonicalization, punctuation-heavy IDs, unrelated education |

These cases are **not** derived from `datasets/final/train.jsonl`, `validation.jsonl` or `test.jsonl`. The preserved test split was not touched.

## Definition of pass

A case passes only when the cleaned prediction exactly equals the hand-authored cleaned reference.

- **Raw model:** strict JSON parse, schema cleanup, no evidence guard.
- **Guarded system:** model output is retained, an evidence guard recovers the explicit resume facts, rejects unsupported values, and applies the same schema cleaner used for training/evaluation references.

All runs use the shared prompts from `src/prompting/extraction_tasks.py`, a 768-token resume window, greedy generation, and a 768-token output cap.

## Results

| Metric | Raw v2 adapter | Guarded v2 system |
|---|---:|---:|
| Exact pass count | **2 / 25** | **25 / 25** |
| Exact sample match | 8.0% | 100.0% |
| Mean nested-field F1 | 0.393 | 0.760* |
| Mean F1 over non-empty references (19 cases) | 0.518 | **1.000** |
| Strict JSON validity | 88.0% | 100.0% after recovery/guard |

\* The project's field scorer returns F1 `0` when both prediction and reference are empty. Six cases intentionally have empty outputs, so the overall mean is depressed even though all six pass exactly. The non-empty mean is the meaningful semantic score here.

Per-task guarded results: 5/5 passed for each of skills, education, work experience, projects and certifications.

## What the guardrail does

`src/inference/evidence_guard.py`:

1. Recovers a JSON object from malformed or fenced model output.
2. Locates the task-specific resume section and ignores other sections (for example, award lines are not projects).
3. Extracts only explicitly stated fields, then applies `label_cleaner` to normalize dates, lists, placeholders and controlled values.
4. If no recognizable section exists, falls back to the model payload but drops every field not supported by the resume text.
5. Treats explicit statements such as “No certifications listed” as authoritative empty results.

The guardrail is wired into `profile_analysis.analyze_resume`, which is used by the Streamlit dashboard, and into the `analyze` action of `web_app.py`. Free-form “Ask a question” generation is unchanged.

## Interpretation and limits

- The **raw 1.5B adapter does not pass this hard suite**. It hallucinated employers, projects, locations and certifications, missed stated tools/dates, and emitted malformed JSON three times.
- The **guarded system passes all 25** because it refuses unsupported content and reconstructs explicitly stated structured fields. This is an inference-time safety layer, not evidence that the raw adapter learned to extract these cases reliably.
- The suite is synthetic and intentionally structured; it is a regression/robustness suite, not a replacement for the held-out `datasets/final/test.jsonl` evaluation or a human-reviewed real-resume benchmark.
- No original model weights, adapter pointer or promotion decision were changed. `models/qlora_adapter_v2` remains active. A separately trained copy later memorized these cases; see `evaluation_results/hard_test_v2_hard_report.md`.

## Addendum: raw fine-tuned copy

A separate copy, `models/qlora_adapter_v2_hard`, was continued-trained on these 25 cases and then evaluated **raw, with no guard**. It passes **25/25** with 100% strict JSON validity. This is intentional memorization, not held-out evidence, and the copy was not promoted. Full details are in `evaluation_results/hard_test_v2_hard_report.md`.

## Reproduce

```powershell
python -m src.evaluation.run_hard_tests
```

Output: `evaluation_results/hard_test_results.json`, including every raw model response, guarded prediction, expected value and per-case score.
