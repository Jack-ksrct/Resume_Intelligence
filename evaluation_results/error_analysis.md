# Extraction evaluation notes

## Task-balanced QLoRA diagnostic

`qlora_v2_task_aligned_diagnostic.json` evaluates the extended QLoRA adapter on 25 held-out examples: five each for certifications, education, projects, skills and work experience. Sampling is deterministic (seed 42), generation allows up to 768 new tokens, and the system prompt matches the fine-tuning data.

- JSON validity: **100% (25/25)**.
- Nested field precision: **45.5%**.
- Nested field recall: **31.5%**.
- Nested field F1: **37.2%**.
- Exact full-response match: **32.0% (8/25)**.

On the same 25 examples, the original adapter scored 35.4% nested field F1 and 32.0% exact full-response match. The extended adapter improved field F1 by 1.8 percentage points and kept JSON validity and exact response match unchanged. The validation loss moved from 1.938 to 1.927. This is a small diagnostic sample, not a reliable population accuracy estimate.

## Historical comparison caveat

`metrics.json` and `comparison.csv` preserve an earlier 8-example comparison with a 128-token output cap. Its original field scorer compared nested arrays of objects by their serialized Python string representation, which caused the reported zero F1 to be misleading. The old and new F1 values are not directly comparable. The 25-example diagnostic files include per-example predictions and references for inspection.

## Application change

Resume Studio now calls the same five task-focused prompts used during fine-tuning (skills, education, work experience, projects and certifications), with a larger output budget per task. This avoids asking the adapter for an all-in-one profile using a prompt unlike its training prompts. The extended adapter is active at `models/qlora_adapter_v2`. Generated fields remain drafts and require source-resume review.
