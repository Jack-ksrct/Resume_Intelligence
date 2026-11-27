# Raw hard-case adapter — `models/qlora_adapter_v2_hard`

**Date:** 2026-11-27  
**Source adapter:** `models/qlora_adapter_v2` (read only)  
**Fine-tuned copy:** `models/qlora_adapter_v2_hard`  
**Training artifact:** `logs/training_results_v2_hard.json`  
**Evaluation artifact:** `evaluation_results/hard_test_results_v2_hard.json`

## What was done

A separate copy of the active v2 adapter was continued-trained on the 25 synthetic hard cases. The original `models/qlora_adapter_v2` directory and `models/active_adapter.json` were not changed.

Training details from `logs/training_results_v2_hard.json`:

| Field | Value |
|---|---:|
| Train examples | 25 |
| Validation examples | 25 |
| Epochs | 40 |
| Steps | 1,000 |
| Train loss | 0.09696 |
| Validation loss | 0.01656 |
| Peak VRAM | 2,325 MiB |
| Elapsed | 623 seconds |

The dataset was built by `src/training/build_hard_case_dataset.py` from `src/evaluation/hard_cases.py`, using the same system prompt, task prompts and cleaned JSON references as the hard-case runner. Training was performed by `src/training/finetune_hard_cases.py` with the config in `config/training_hard_cases.yaml`.

## Raw evaluation

`src/evaluation/run_hard_tests.py --adapter models/qlora_adapter_v2_hard` used the same prompts, 768-token resume window, greedy decoding and 768-token output cap as the original hard test. Raw means **strict JSON parse + schema cleanup, with no evidence guard**.

| Metric | Original raw v2 | Raw v2-hard copy | Guarded original v2 |
|---|---:|---:|---:|
| Exact pass count | 2 / 25 | **25 / 25** | 25 / 25 |
| Exact sample match | 8.0% | **100.0%** | 100.0% |
| Strict JSON validity | 88.0% | **100.0%** | 100.0% after recovery |
| Mean nested-field F1* | 0.393 | **0.760** | 0.760 |
| Mean F1 over non-empty references (19 cases) | 0.518 | **1.000** | 1.000 |

\* The scorer returns F1 `0` when both prediction and reference are empty; six cases intentionally have empty references. All 25 exact-match checks pass for the raw v2-hard copy.

Per-task raw results for `v2_hard`: **5/5** for skills, education, work experience, projects and certifications.

## Critical caveat

This result is **memorization of the 25 hard cases**, not independent evidence of improved extraction quality. Those cases were used as both training and validation data for the copy. The suite can no longer be described as held out for `models/qlora_adapter_v2_hard`.

The copy was **not promoted**. `models/active_adapter.json` still points to `models/qlora_adapter_v2`. A later v2/v3 comparison on the untouched held-out split did pass the pre-registered promotion rule for v3, but v3 was not deployed by explicit decision; that comparison is recorded in `evaluation_results/adapter_comparison.json`. Promotion of any adapter should be based on a larger, untouched evaluation set with no material regression.

## Reproduce

```powershell
python -m src.training.build_hard_case_dataset
python -m src.training.finetune_hard_cases
python -m src.evaluation.run_hard_tests --adapter models/qlora_adapter_v2_hard --output-file evaluation_results/hard_test_results_v2_hard.json
```

The training script refuses to overwrite a non-empty output directory, so remove or rename `models/qlora_adapter_v2_hard` before re-running it from scratch.
