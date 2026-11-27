# Measured model status

**Date:** 2026-11-27  
**Active adapter:** `models/qlora_adapter_v2`  
**Status pointer:** `models/active_adapter.json`

| Model / adapter | Status | Measured evidence | Decision |
|---|---|---|---|
| `models/base/Qwen2.5-1.5B-Instruct` | Immutable local base | Required by every adapter | In use |
| `models/qlora_adapter` | Original two-epoch adapter | Historical diagnostic only | Retained for comparison |
| `models/qlora_adapter_v2` | **Active** | Raw hard suite 2/25; guarded hard suite 25/25; fresh guarded suite 10/10 | Kept active |
| `models/qlora_adapter_v2_hard` | Separate fine-tuned copy | Raw hard suite 25/25 after 40 epochs on those exact cases; fresh raw suite 1/10 | **Not promoted**; memorization result |
| `models/qlora_adapter_v3` | Completed, validated candidate | 3 epochs after resuming from `checkpoint-612`; held-out F1 0.3815 vs v2 0.2081; JSON 100% vs 84%; exact 26% vs 2%; loss 0.3080 vs 1.3765 | **Promotion recommended but not deployed** (pointer remains v2) |

## Inference path

- `src/inference/profile_analysis.analyze_resume()` applies `evidence_guard.guard_prediction()` after each task prompt.
- The Streamlit dashboard uses that guarded path for profile analysis.
- `src/application/web_app.py` uses the same guarded path for its `analyze` action.
- Free-form question answering remains unguarded generation and must still be verified against the resume.

## Fresh held-out sanity suite

A separate 10-case suite was authored after the 25 hard cases were used for the `v2_hard` copy. None of its resumes were used for training either adapter.

| Column | Exact passes |
|---|---:|
| Raw active v2 | 1/10 |
| Guarded active v2 | 10/10 |
| Raw v2-hard | 1/10 |
| Guarded v2-hard | 10/10 |

This confirms that the raw fine-tuned copy did not generalize from the memorized 25 cases; it does not replace a larger human-reviewed benchmark. See `evaluation_results/fresh_validation_report.md`.

## Promotion rule

No adapter was promoted from the hard-case result. The pre-registered comparison rule used a 50-sample task-balanced untouched test split, identical prompts, a 768-token resume window and greedy generation; it requires a nested-field F1 gain of at least 2.0 percentage points and no material regression in JSON validity, exact match or validation loss.

`evaluation_results/adapter_comparison.json` records the completed v2/v3 run: v3 gains **+17.34 pp F1**, **+16 pp JSON validity**, **+24 pp exact match** and **−1.0685 validation loss**. The rule therefore returns `promote: true`. By explicit decision the active pointer was left at v2, so v3 is recorded as **promotion recommended, not deployed**. A later deployment should additionally re-check the guarded hard suite with v3 before switching.

## Artifacts

- `evaluation_results/hard_test_results.json` — raw v2 / guarded v2 on 25 hard cases.
- `evaluation_results/hard_test_results_v2_hard.json` — raw v2-hard on the same 25 cases after training.
- `logs/training_results_v2_hard.json` — measured training record for the copy.
- `evaluation_results/fresh_validation_results.json` — new held-out sanity suite (not used for training).
- `evaluation_results/adapter_comparison.json` — held-out v2/v3 comparison with per-task metrics and the pre-registered decision.
- `logs/training_results_v3.json` — measured v3 training record after checkpoint resume.
- `evaluation_results/security_assessment.md` — local-only security review and applied hardening.
- `evaluation_results/dependency_upgrade_plan.md` — staged dependency remediation; all stages now applied and verified.
- `evaluation_results/live_test_report.md` — end-to-end Streamlit test with a hand-authored DOCX; guard/UI fixes and post-fix results.
