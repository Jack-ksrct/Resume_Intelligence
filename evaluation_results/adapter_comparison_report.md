# Held-out v2/v3 adapter comparison

**Date:** 2026-11-27  
**Artifact:** `evaluation_results/adapter_comparison.json`  
**Decision:** pre-registered promotion rule returns `promote: true`; **not deployed** — `models/active_adapter.json` remains on v2 by explicit decision.

## Protocol

- 50 task-balanced examples (10 per task) from the untouched `datasets/final/test.jsonl`; no example was used for v3 training or tuning.
- Identical prompts, system prompt, 768-token resume window, greedy decoding and 768-token output cap for both adapters.
- Both references use the same `label_cleaner.py` output; raw-reference metrics are also retained in the JSON artifact.
- Common validation loss is computed on a separate 50-sample task-balanced split from `datasets/final_v3/validation.jsonl`.
- Generation predictions are cached under a signature covering sample IDs, prompts, adapter path, token cap and seed, so a later crash cannot discard completed generations.

## Results (cleaned reference)

| Metric | Current (v2) | Candidate (v3) | Delta |
|---|---:|---:|---:|
| JSON validity | 0.8400 | 1.0000 | +0.1600 |
| Precision | 0.2278 | 0.4091 | +0.1812 |
| Recall | 0.1915 | 0.3574 | +0.1659 |
| Nested-field F1 | 0.2081 | 0.3815 | **+0.1734** |
| Exact response match | 0.0200 | 0.2600 | +0.2400 |
| Common validation loss | 1.3765 | 0.3080 | −1.0685 |
| Training-run validation loss | 1.9272 | 1.9577 | +0.0305 |

Raw-reference F1 is 0.2136 (v2) vs 0.3734 (v3); raw exact match is 0.02 vs 0.26.

### Per-task F1 / exact match

| Task | v2 F1 | v3 F1 | v2 exact | v3 exact |
|---|---:|---:|---:|---:|
| certifications | 0.089 | 0.211 | 0.10 | 0.30 |
| education | 0.509 | 0.730 | 0.00 | 0.30 |
| projects | 0.000 | 0.065 | 0.00 | 0.70 |
| skills | 0.219 | 0.431 | 0.00 | 0.00 |
| work_experience | 0.127 | 0.242 | 0.00 | 0.00 |

## Promotion rule

Thresholds fixed before the run: ≥0.02 nested-field F1 gain; JSON validity drop ≤0.02; exact-match drop ≤0.05; common validation-loss increase ≤0.05.

v3 clears every threshold (+0.1734 F1, +0.16 JSON validity, +0.24 exact match, −1.0685 loss). The small common validation-loss delta (+0.0305) between the two *training-run* records is not part of the rule and remains below the 0.05 allowance anyway.

## Limitations

- 50 samples support a comparison decision, not a population accuracy estimate.
- The evidence guard sits on top of the active adapter in both apps; this comparison measures raw adapter output only. A v3 deployment should re-run the guarded hard suite before switching the pointer.
- `v2_hard` was excluded from this comparison because its 25 hard cases were used as training data.
