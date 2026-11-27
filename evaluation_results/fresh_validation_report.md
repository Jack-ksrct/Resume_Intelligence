# Fresh validation — 10-case held-out sanity suite

**Date:** 2026-11-27  
**Active adapter:** `models/qlora_adapter_v2`  
**Compared adapter:** `models/qlora_adapter_v2_hard`  
**Artifacts:** `src/evaluation/fresh_validation_cases.py`, `src/evaluation/run_fresh_validation.py`, `evaluation_results/fresh_validation_results.json`

## Scope

This is a **10-case fresh sanity suite** (exactly two cases per task) for generalization after the separate 25-case memorization demonstration. It is **not** a 25-case benchmark and is not a replacement for the project's held-out `datasets/final` evaluation.

The resumes are hand-authored synthetic text, distinct from the old 25 hard cases and not derived from `datasets/final`. `models/qlora_adapter_v2_hard` was trained on the OLD 25 cases only; none of these 10 cases were used for training either adapter.

## Definition of pass

A column passes a case only when its prediction exactly equals the hand-authored cleaned reference. Both models use the shared prompts from `src/prompting/extraction_tasks.py`, the same 768-token resume window, greedy generation and a 768-token output cap. Each adapter generates one output per case; the raw and guarded columns for that adapter are derived from that same output.

- **Raw:** strict JSON parse + `label_cleaner` schema cleanup, no guard.
- **Guarded:** `recover_json_object` + `guard_prediction` + `label_cleaner` schema cleanup.

## Summary

| Column | Exact passes | Rate |
|---|---:|---:|
| raw v2 | 1 / 10 | 10% |
| guarded v2 | 10 / 10 | 100% |
| raw v2-hard | 1 / 10 | 10% |
| guarded v2-hard | 10 / 10 | 100% |

| Task | n | raw v2 | guarded v2 | raw v2-hard | guarded v2-hard |
|---|---:|---:|---:|---:|---:|
| `certifications` | 2 | 1 | 2 | 1 | 2 |
| `education` | 2 | 0 | 2 | 0 | 2 |
| `projects` | 2 | 0 | 2 | 0 | 2 |
| `skills` | 2 | 0 | 2 | 0 | 2 |
| `work_experience` | 2 | 0 | 2 | 0 | 2 |

## Per-case results

| Case | Task | raw v2 | guarded v2 | raw v2-hard | guarded v2-hard |
|---|---|---|---|---|---|
| `fresh-skills-01` | `skills` | FAIL | PASS | FAIL | PASS |
| `fresh-skills-02` | `skills` | FAIL | PASS | FAIL | PASS |
| `fresh-education-01` | `education` | FAIL | PASS | FAIL | PASS |
| `fresh-education-02` | `education` | FAIL | PASS | FAIL | PASS |
| `fresh-work-01` | `work_experience` | FAIL | PASS | FAIL | PASS |
| `fresh-work-02` | `work_experience` | FAIL | PASS | FAIL | PASS |
| `fresh-projects-01` | `projects` | FAIL | PASS | FAIL | PASS |
| `fresh-projects-02` | `projects` | FAIL | PASS | FAIL | PASS |
| `fresh-certifications-01` | `certifications` | FAIL | PASS | FAIL | PASS |
| `fresh-certifications-02` | `certifications` | PASS | PASS | PASS | PASS |

## Failures

- **raw v2:** `fresh-skills-01`, `fresh-skills-02`, `fresh-education-01`, `fresh-education-02`, `fresh-work-01`, `fresh-work-02`, `fresh-projects-01`, `fresh-projects-02`, `fresh-certifications-01`
- **raw v2-hard:** `fresh-skills-01`, `fresh-skills-02`, `fresh-education-01`, `fresh-education-02`, `fresh-work-01`, `fresh-work-02`, `fresh-projects-01`, `fresh-projects-02`, `fresh-certifications-01`

## Interpretation

Raw adapter results test the model alone. Guarded results test the full inference path used by the application; the guard reconstructs facts explicitly stated in recognized resume sections and cleans them deterministically. A guarded pass is therefore evidence about the guarded system's robustness on these formats, not proof that the raw adapter learned the cases.

If any guarded case fails, it is reported above without tuning the guard or these cases to make it pass. No model weights, adapter pointer, training data or earlier evaluation artifact were modified.

## Reproduce

```powershell
python -m src.evaluation.run_fresh_validation
```
