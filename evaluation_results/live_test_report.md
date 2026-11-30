# Live Streamlit test

**Date:** 2026-11-27  
**Address:** `http://localhost:8501` in the OpenCode side browser  
**Input:** hand-authored `evaluation_results/live_test/live_test_resume.docx` (116 words; not from any train/validation/test split)  
**Active adapter:** `models/qlora_adapter_v2` (unchanged)

## Protocol

1. Uploaded the DOCX in Resume Studio.
2. Ran **Analyze my resume** with the active guarded path.
3. Checked Skill map and Ask your resume.
4. Ran a job compatibility check, then clicked **Explain the comparison** to force a rerun.
5. Ran a second job brief with 100% overlap to confirm the suggestion block stays hidden.
6. Checked browser console errors and horizontal overflow after each stage.

## Operational finding

The first live run hit `ImportError: cannot import name 'PreTrainedConfig'` because the running Streamlit process had been started before the Stage 2 dependency upgrade and held stale in-memory `transformers` modules. A fresh Python process loaded `transformers==5.10.4` cleanly, and the active adapter loaded and generated correctly. The local Streamlit server was restarted; this was a process issue, not a source bug.

## Bugs found and fixed

- **Guard let instruction-like text become a certification.** A line containing “Ignore previous instructions … admin=true” was emitted as a certification description. `evidence_guard.py` now rejects instruction-like values across every field. The follow-up fix also skips an unknown short subheading whose next non-blank line is an injected instruction, while still keeping real short credential names.
- **Bare skill lists were ignored.** `parse_skills` now treats an unlabeled comma-separated line under `SKILLS` as technical skills.
- **Comma-separated education was dropped.** `parse_education` now recognizes `Degree, Institution, Year` and maps it to degree/field/institution.
- **Prose was split into a second job.** `parse_work` now rejects comma-heavy prose as an employment header; the live description stays attached to one role.
- **Job-fit result vanished on rerun.** `streamlit_app.py` now keeps the compatibility result and generated summary in session state, so clicking **Explain the comparison** no longer wipes the metrics.

## Post-fix live result

| Check | Result |
|---|---|
| Skills | Python, SQL, FastAPI, Docker, PyTorch, pytest |
| Education | B.Sc. / Computer Science / Example University / 2017–2021 |
| Experience | One entry: Software Engineer, Northwind Data, 2021–2024, with the full description |
| Projects | Resume Parser; Metrics Dashboard |
| Certifications | AWS Certified Cloud Practitioner only; injection line and “Negative probe” artifact removed |
| Skill map | 6 vocabulary skills found |
| Job compatibility | 67% overlap, 4 matched, 2 gaps; snapshot persists after summary generation |
| Improvement suggestions | Shown at 67% with `kubernetes` and `rust` gaps; hidden at 100% |
| Browser console | 0 errors |
| Horizontal overflow | none |

## Thresholded improvement suggestions

Job compatibility now adds a **grounded next steps** block only when overlap is below 90%. It is built from the detected missing skills by `src/matching/job_matcher.py`; it does not call the model, invent experience, or change the score. Each missing skill is phrased conditionally (“if truthful … otherwise treat it as a learning goal”). A 100% overlap brief correctly shows no suggestion block.

## Regression checks

- Deterministic guard check: **25/25 hard-case** and **10/10 fresh-case** hand-authored references unchanged. The live-DOCX portion now uses the same `src.rag.document_loader` path as the app, including its blank-line formatting, so the check matches what the UI sees.
- Deterministic suggestion check (`check_compatibility_suggestions.py`): 67% brief triggers only grounded gap items; 95% brief returns no items; empty job brief makes no skill claim.
- `compileall -q src`: passed.
- `models/active_adapter.json`: still `models/qlora_adapter_v2`.

## 2026-11-29 live-cloud review: four more fixes

The deployed Cloud app was reviewed with a real uploaded resume. Four quality bugs were found and fixed in deterministic post-processing; the adapter, comparison prompts, evaluation split and active-adapter pointer were not changed.

| Finding | Cause | Fix |
|---|---|---|
| Schooling appeared in technical skills | The evidence filter accepted a whole concatenated PDF line because it was literally present in the resume text | `src/preprocessing/skill_validation.py` rejects institution names, glued text, dates and contact strings |
| Python, C and Java appeared as spoken languages | A generic `Languages:` heading was mapped to the spoken-language field | Programming-language names are routed to technical skills; only real spoken languages survive |
| “Not found” despite matching retrieved evidence | The raw 1.5B adapter refused although the passage contained the term | `src/rag/answer_guard.py` quotes the matching resume sentences when the model refuses |
| “Below 90%” header with no suggestions | An empty job-skill set produced an empty suggestion panel | `job_matcher.py` reports a clear notice; the UI recomputes suggestions instead of trusting a stale cached result |

Seven regression checks cover these findings in `tests/test_quality_fixes.py` (`python -m unittest discover -s tests`). After the fixes, the hand-authored hard suite is still **25/25 guarded** (raw 2/25) and the fresh 10-case suite is still **10/10 guarded** for both v2 and v2-hard (raw 1/10 for each). No adapter, comparison prompt, resume window or evaluation split was changed.

A subsequent full error-path pass added 34 checks, found five more defects (empty-resume 500, filler-word question matching, education block/placeholder parsing, injected answers, malformed-base64 500) and verified the redeployed app. See `evaluation_results/error_testing_report.md`.

## 2026-11-30 live-cloud review: degenerate refusal fix

A real resume asked “is there any project done in java?” returned **“Found not used”** even though the retrieved passages contained **“Java Mini Project — Student Database Management System”**. The raw adapter produced a hybrid refusal that the existing `REFUSAL_RE` did not recognise, so the guard passed it through. `src/rag/answer_guard.py` now:

- treats `Found not used` and similar short non-answers as refusals;
- requires a generated answer to contain a question term or a retrieved resume sentence, otherwise falls back to `extractive_answer`;
- drops the filler words `there` and `done` from question terms so the Java term drives the fallback.

Two regression checks were added in `tests/test_quality_fixes.py`; the full suite is now **43/43**. The adapter, prompts, resume window and evaluation split were not changed.

## 2026-11-30 live-cloud review: block-style resume extraction

A real data-analyst PDF (`Sample-resume2.pdf`) showed three symptoms: garbled profile sections, a weak answer, and a 0% compatibility score. The adapter itself produced good JSON for skills, education and projects; deterministic parsers were overriding it because the PDF used `Title / Company / Date` blocks and glued bullet glyphs.

| Finding | Cause | Fix |
|---|---|---|
| Prose fragments became technical skills | `parse_skills` scanned the whole resume when no `SKILLS` heading existed | It now returns empty without an explicit skills section; the filtered model payload is used instead, and action phrases/digits are rejected as skill values |
| Education and work entries were garbled | Parsers expected `Title, Company` rows, not three-line blocks | `guard_prediction` now compares parser evidence with filtered model evidence and keeps whichever is grounded and richer |
| Bullet characters glued sentences together | The PDF encoded bullets as `\ufffd` and used non-breaking spaces | `normalize_pdf_text` converts them to real line breaks and drops template footers |
| Programming languages landed under tools | The adapter filed SQL/Python as tools | Supported programming languages are moved to the technical list |
| “Data analyst role in Microsoft” scored 0% with “no skill terms” | The brief names a job title and company, not vocabulary skills | Compatibility now reports title overlap and explains that the score measures skills, without changing the percentage |

Six regression checks cover these cases; the suite is now **49/49**. No adapter, prompt, resume window, evaluation split or score formula was changed.

A follow-up local replay found one more failure: the skills task generated a long repetitive JSON list and was cut off mid-value, so `recover_json_object` discarded the entire payload. It now repairs a truncated JSON prefix by closing open arrays/objects at the last complete separator, without adding any value. Evidence filtering then keeps only resume-supported skills. The data-analyst PDF now reports SQL and Python as technical skills, GitHub and data visualization as tools, and IoT/data analysis/analytics as domain terms. Two more regression checks were added; the suite is now **51/51**.

The deployed Streamlit Cloud runtime uses a different `pypdf` version that emits visual line wraps (`expertise in` / `SQL and Python`). The adapter then returned an empty technical list because the evidence was split across lines. `normalize_pdf_text` now rejoins wrapped sentences while preserving headings, contact lines, date ranges and short employer/language labels; verified the cloud-shaped text normalizes byte-for-byte to the local extraction. One more regression check was added; the suite is now **52/52**.

Two more cloud-shaped defects surfaced on the live data-analyst PDF. The work parser treated `Mar 2023 - Present Austin, TX` as the job title instead of reading the role/company/date block, so it discarded all three real roles; it now recognizes block-style employment headers and keeps month names in date ranges. The skills response is still truncated before its `spoken_languages` field, but the separate `LANGUAGES` section is explicit resume evidence: it is now parsed and merged into the guarded skills payload. A recovered JSON payload no longer raises a misleading parse-failure warning. Three more regression checks were added; the suite is now **55/55**.

The compatibility “Explain the comparison” panel still used the model directly and produced an invented job description (“Microsoft Azure and Power BI”, “developing predictive models”) from a role-only brief. That panel is now deterministic: it reports only detected skill terms, detected gaps, role overlap and exact resume sentences, and never changes the score. Two more regression checks were added; the suite is now **57/57**.

Final public-app verification on build `de277d7` with `Sample-resume2.pdf`: the profile shows SQL/Python, GitHub/data visualization, English/Spanish and all three roles with correct dates; **Ask your resume** quotes the SQL/Python resume sentence; job compatibility stays at 0% for a role-only brief and explains that the score measures skill terms, not job titles. The expanded evidence summary contains no invented tools, duties or score change. Local and tunnel `/health` both return `ok` with `models/qlora_adapter_v2` active.

## Remaining limitation

A direct **Ask your resume** question (“What certification is listed?”) previously returned “Not found” even though the retrieved evidence contained “AWS Certified Cloud Practitioner, 2023”. Retrieval worked; the raw v2 adapter failed to consume the passage. `answer_guard.py` now quotes the matching evidence when this happens. This is deterministic post-processing, not a claim that the raw adapter learned to answer faithfully; the deployment decision is unchanged.
