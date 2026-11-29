# Resume Intelligence LLM

An educational, local Python CLI for resume analysis, evidence-grounded skill extraction, job description comparison and resume question answering. It uses the requested Qwen2.5-1.5B-Instruct base model, a QLoRA adapter, and a separate optional local FAISS retrieval path. It does not make hiring decisions.

## Problem statement and objectives

Resume and job-description information is unstructured, which makes evidence-backed profile extraction and skills comparison difficult to inspect. This project demonstrates how NLP preprocessing, a pretrained transformer, supervised QLoRA, prompt design and local RAG can support those tasks in a command-line educational tool.

Objectives:

- Extract structured resume fields and job requirements without inventing unsupported facts.
- Compare resume and job skills with a transparent Python score and evidence.
- Fine-tune the specified Qwen model locally with a memory-conscious QLoRA adapter.
- Compare the original model, adapter and adapter-plus-retrieval using held-out data.
- Demonstrate the syllabus prompt patterns, evaluation measures and fairness limitations.

## Status and honesty

This repository contains the implementation and reproducible pipeline. It records downloaded data, training outcomes and evaluation metrics only after those stages really complete. No adapter or model metrics are fabricated. The exact local GPU and training result belong in `logs/training_results.json`; check `datasets/download_report.json` before claiming any dataset succeeded. Dataset A's source resumes may have different underlying rights: inspect each source and do not redistribute raw data.

### Current model status

| Adapter | Status | Evidence |
|---|---|---|
| `models/qlora_adapter_v2` | **Active** | Raw hard suite 2/25; guarded hard suite 25/25; fresh guarded suite 10/10. |
| `models/qlora_adapter_v2_hard` | Separate copy, **not promoted** | Raw hard suite 25/25 on its training cases; fresh raw suite 1/10. |
| `models/qlora_adapter_v3` | **Promotion recommended, not deployed** | 3 epochs; held-out 50-sample comparison: F1 0.3815 vs v2 0.2081 (+17.34 pp), JSON validity 100% vs 84%, exact match 26% vs 2%, common validation loss 0.3080 vs 1.3765. |

`models/active_adapter.json` still points to v2 by explicit decision; v3 is a validated candidate but was not deployed. Profile analysis applies the evidence guard in both the Streamlit dashboard and the browser app. See `evaluation_results/model_status.md` and `evaluation_results/adapter_comparison.json` for the measured record. No promotion decision was taken from memorized hard-case results. A live end-to-end Streamlit test with a hand-authored DOCX is recorded in `evaluation_results/live_test_report.md`.

## Architecture

```text
HF source data -> raw snapshots -> conservative preprocessing -> final chat JSONL
                                                    -> QLoRA SFT -> adapter
Resume PDF/DOCX -> document text -> (optional FAISS retrieval) -> Qwen + adapter -> CLI answer
```

### Repository layout

The root keeps only the files needed to launch or configure the app. Supporting material is grouped by purpose:

- `src/`, `model_server.py`: application, inference, RAG, preprocessing and the laptop API.
- `config/`, `tests/`: training configurations and automated checks.
- `datasets/`, `models/`: local data and weights, ignored by Git except the active-adapter pointer.
- `evaluation_results/`, `logs/`: held-out metrics, reports and runtime evidence.
- `assets/`, `logo.png`: dashboard assets.
- `scratch/`: ignored local diagnostic scripts. Nothing in this folder is required to run the app.

### Model concepts

- **Pretrained model:** the original Qwen2.5-1.5B-Instruct weights in `models/base/`.
- **Fine-tuned model:** the base model combined with the learned adapter for this task.
- **LoRA:** trains low-rank matrices while freezing the pretrained weights.
- **QLoRA:** loads frozen weights in 4-bit NF4 with double quantization and FP16 computation, then trains LoRA weights to reduce VRAM use.
- **RAG:** retrieves relevant local resume passages and supplies them as context at inference time. RAG does not update model weights and is reported separately.

Full fine-tuning updates every model parameter and needs substantially more VRAM/storage. LoRA keeps the base weights frozen and learns small adapter matrices. QLoRA adds 4-bit quantization of the frozen base so adapter fine-tuning fits a smaller GPU. RAG changes the context supplied at inference; it is not a fourth parameter-training method.

## Data sources and rights

The downloader records immutable repository revisions, card metadata, file counts and failures in `datasets/download_report.json` and each raw dataset's `source_metadata.json`.

| Dataset | Repository | Intended use |
|---|---|---|
| Resume Parser | [md-zain/resume-parser-dataset](https://huggingface.co/datasets/md-zain/resume-parser-dataset) | supervised resume extraction; preserve upstream splits |
| Job matching | [nonameee12233/job-resume-matching](https://huggingface.co/datasets/nonameee12233/job-resume-matching) | separate `cv.csv`, `job.csv`, `matches.csv`; inspect IDs before any joins |
| Skill extractor | [keerthanshetty/resume-skill-extractor-dataset](https://huggingface.co/datasets/keerthanshetty/resume-skill-extractor-dataset) | skill and job-description tasks where labels exist |
| Annotated NER | [Mehyaar/Annotated_NER_PDF_Resumes](https://huggingface.co/datasets/Mehyaar/Annotated_NER_PDF_Resumes) | spans only after offset and label validation |
| OpenSporks | [opensporks/resumes](https://huggingface.co/datasets/opensporks/resumes) | supplementary category/text analysis, never treated as parsed ground truth |

Repository-level license metadata is not a substitute for source-level rights review. Retain attribution and do not redistribute data unless permitted.

The skill-extractor dataset card says its title/summary/required-skill labels were generated with Gemini 2.5 Flash Lite and names two source job-description datasets. This project uses its supplied title and required-skill labels without calling that API and records the attribution in preprocessing metadata. The resume-parser repository is a derived multi-source corpus with no single license asserted in its card; its source PDFs and annotations need separate rights review. The NER data uses manually labeled spans according to its card; the OpenSporks category denotes the originating resume example category, not extraction ground truth.

## Preprocessing

Text is Unicode-normalized; whitespace is cleaned; email, URL and phone patterns can be anonymized. Case, dates, punctuation, programming-language names and technical tokens are preserved. The selected tokenizer is used to pack long source annotation lists into bounded task responses. One task is selected deterministically per source resume; any chunks for that chosen task are retained. This keeps the run tractable on 6 GB VRAM while preserving the upstream split. Duplicate messages are removed, malformed targets are skipped, and the train script filters only records whose complete response cannot fit the configured sequence length. Split and record counts are written to the download/preprocessing reports. No synthetic examples are added. The test split is never included in the training dataset.

## QLoRA settings

The starter configuration is in `config/training_config.yaml`: NF4 4-bit, double quantization, FP16 quantized-layer compute; LoRA rank 8, alpha 16, dropout 0.05, target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`; two epochs; batch size 1; accumulation 8; 2e-4 learning rate; 512 tokens; gradient checkpointing; `paged_adamw_8bit`. Trainer AMP is disabled because this Windows PyTorch build’s GradScaler failed on a BF16 intermediate gradient; the quantized layers still compute in FP16. To keep the 6 GB GPU run tractable, the current configuration caps the training/evaluation sample at 600/60 examples per extraction task using a fixed seed; the full split files remain available. Evaluation/checkpointing are per epoch. `src/training/train.py` refuses CPU-only training. If CUDA OOM occurs, the script retries with shorter lengths and records the setting; do not claim success unless the CUDA trainer exits normally and the adapter exists.

## Prompt experiments

The `src/prompting/` modules demonstrate zero-shot, one-shot, few-shot, evidence-only concise reasoning (without exposing hidden chain-of-thought), controlled ReAct actions, repeated-answer self-consistency and alternative career paths. Compare methods using the same held-out examples; do not treat prompting as a parameter update.

## RAG

PDFs use a LangChain PDF loader; DOCX is loaded locally. Text is split into overlapping chunks, embedded with a local Hugging Face sentence-transformer, indexed in FAISS and searched for relevant evidence. The retrieved context is passed to the fine-tuned model. No external embedding service is used. RAG and QLoRA are separate components.

## Evaluation

The evaluation module reports JSON validity, field precision/recall/F1, exact sample match, BLEU and response-token perplexity conditioned on the same held-out prompt (RAG includes retrieved context). BLEU is a surface n-gram measure and penalizes valid paraphrases; exact JSON matching is brittle. The job-matching benchmark evaluates candidate-ID-held-out skill-score agreement and NDCG@5 against its ordinal source labels; its labels contain no negative class, so precision@K is reported as uninformative. Category fairness is evaluated only where the held-out resume maps unambiguously to a source category; no protected-attribute ranking is performed. The code does not invent absent metrics. Evaluation writes `evaluation_results/metrics.json`, `comparison.csv` and `job_matching_metrics.json`. Inspect false positives/negatives manually.

## Installation

Use Python 3.10-3.12, a compatible NVIDIA driver/CUDA PyTorch wheel, and enough disk for the model, datasets, caches and checkpoints. Windows QLoRA support depends on the installed bitsandbytes build; verify CUDA and NF4 loading before a full run. On the inspected machine, the usable Python is Codex's bundled Python 3.12 at `C:\Users\Jack\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe`; the `python` Windows Store alias is not runnable.

```powershell
$PY = 'C:\Users\Jack\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
& $PY -m pip install --upgrade pip
# Install a CUDA-enabled PyTorch wheel matching the local driver from pytorch.org
& $PY -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& $PY -m pip install -r requirements.txt
```

## Run

From this project root:

```powershell
$PY = 'C:\Users\Jack\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
& $PY -m src.preprocessing.download_datasets
& $PY -m src.preprocessing.prepare_datasets
& $PY -m src.training.download_model
& $PY -m src.training.base_smoke_test
& $PY -m src.rag.download_embeddings
& $PY -m src.training.train
& $PY -m src.evaluation.model_comparison
& $PY -m src.application.main analyze .\resume.pdf
& $PY -m src.application.main skills .\resume.docx
& $PY -m src.application.main job .\job.txt
& $PY -m src.application.main match .\resume.pdf .\job.txt
& $PY -m src.application.main ask .\resume.pdf "Which projects mention Python?"
& $PY -m src.application.main career .\resume.pdf .\jobs.csv
& $PY -m src.application.main improve .\resume.pdf
& $PY -m src.application.main prompts .\resume.pdf
& $PY -m src.evaluation.completion_report
```

Streamlit dashboard (loopback only):

```powershell
& $PY -m streamlit run src/application/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
# Open http://127.0.0.1:8501 in your browser
```

The dashboard opens with a plain-language home page that explains the three simple steps and links directly to resume upload and job comparison; model metrics and training details stay on the About page. It also includes resume analysis, skill extraction, evidence-grounded resume questions with local retrieval, job compatibility, model metrics and training details. When lexical overlap is below 90%, job compatibility shows grounded improvement suggestions built only from detected missing skills; they never claim experience you did not list. PDF/DOCX uploads are parsed from a temporary local file and removed after extraction. Stop the server with Ctrl+C. The former minimal standard-library UI remains available via `& $PY -m src.application.web_app` on port 8765.

The model download step may require Hugging Face access. Use the generated `models/base/Qwen2.5-1.5B-Instruct/` for the immutable base and `models/qlora_adapter_v2/` for the active adapter. The adapter depends on the base model and is not a standalone model. The original adapter remains in `models/qlora_adapter/` for comparison.

For hosted deployment, the easiest option is a single Hugging Face Space running the Streamlit UI and the standalone merged model `jack-p-0607/resume_intelligence_llm`. Set `HF_MODEL_ID` in Space Secrets; add `HF_TOKEN` only if that model repo is private. With `HF_MODEL_ID` set, inference loads the merged model from Hugging Face; with it unset, local v2 behavior is unchanged. See `DEPLOYMENT.md` for the full setup.

## Limitations and safety

The small 1.5B model can miss fields or generate malformed output. Resume text can include sensitive personal data; keep files local and inspect redaction before training. Job comparison is a transparent lexical overlap baseline, not a validated suitability judgment. Never use the tool for automatic hiring or rejection. Fairness claims require relevant and lawful evaluation data.

The local-only browser app now validates loopback `Host`/`Origin`, requires JSON content type and a CSRF token, serializes and time-limits model requests, returns generic errors, pins the embedding snapshot, rejects unsafe FAISS deserialization, and validates resolved model paths. Training no longer falls back to an unpinned remote base model. All staged dependency upgrades are applied (`transformers==5.10.4`, non-yanked; LangChain 1.x; sentence-transformers 5.x). `pip check`, compile/import/smoke tests, RAG import checks and `pip-audit` all pass with zero known advisories. See `evaluation_results/security_assessment.md` and `evaluation_results/dependency_upgrade_plan.md`.

The application therefore runs an **evidence guard** after generation: it recovers malformed JSON, extracts only explicitly stated section fields, rejects unsupported values and applies the same label cleanup used for references. The active raw adapter (`models/qlora_adapter_v2`) passes only **2/25** hand-authored hard cases; the guarded inference path passes **25/25**. See `evaluation_results/hard_test_report.md` for the exact definition, configuration, per-task results and limitations. This is an inference-time safety layer, not a claim that the raw weights learned the hard cases.

A separately fine-tuned copy, `models/qlora_adapter_v2_hard`, passes **25/25 raw** because it was trained on those 25 cases. That suite is therefore a memorization check for the copy, not held-out evidence, and the copy was not promoted. On a fresh 10-case suite it passes only **1/10 raw**, while the guarded path passes **10/10** for both adapters. See `evaluation_results/hard_test_v2_hard_report.md` and `evaluation_results/fresh_validation_report.md`.

The 2026-11-29 live-cloud review found four further inference-quality bugs, all fixed in deterministic post-processing without changing the adapter, prompts used for adapter comparison, or any evaluation split: education rows glued into technical skills, programming languages listed as spoken languages, "Not found" answers despite matching retrieved evidence, and an empty suggestion panel for role briefs with no detectable skills. `src/preprocessing/skill_validation.py` filters implausible skill values and distinguishes code languages from spoken languages; `src/rag/answer_guard.py` quotes matching resume sentences when the model refuses; and `src/matching/job_matcher.py` reports a clear notice instead of an empty gap panel. Run `python -m unittest discover -s tests` for the regression checks. A later error-path pass added `tests/test_error_paths.py`, raising the suite to 41 checks: malformed inputs, prompt injection, auth/Host/Origin enforcement, network failures, token-budget truncation, empty resumes, malformed base64 uploads and empty job briefs. An empty `/answer` request now returns a safe "Not found" response instead of a 500, and instruction-like lines embedded in a resume are never surfaced as facts. See `evaluation_results/error_testing_report.md`.

## Future improvements

Next, add representative human-reviewed extraction labels, improve skill synonym handling, and evaluate retrieval recall and answer faithfulness on a separate query set. A fresh 10-case held-out sanity suite now checks generalization after the 25 hard cases were used to train the `v2_hard` copy; it is not a replacement for a larger human-reviewed benchmark. Do not use protected attributes to rank candidates.

## Actual run results

The run used an **NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB reported)**. All five requested datasets downloaded successfully. Final upstream-preserving JSONL counts are **17,375 train, 1,072 validation and 2,056 test**; the capped run used **2,948 train and 296 validation examples** after the 512-token response-length filter. Training continued from the saved two-epoch checkpoint for one more epoch: **3 epochs / 1,107 steps**, about **103 minutes cumulative**, training loss **1.9947**, final validation loss **1.9272**, peak recorded VRAM **2,565 MiB**. The active adapter is in `models/qlora_adapter_v2/`; the original adapter and checkpoint remain in `models/qlora_adapter/` and `models/checkpoints/`.

The historical three-system comparison below is an exploratory **8-example** run capped at 128 generated tokens. Its original nested-field scorer was defective, so its zero field scores are not valid. A corrected deterministic task-balanced diagnostic evaluates **25 held-out examples** (five each for certifications, education, projects, skills and work experience) with the training system prompt and 768 generated tokens:

| Adapter | JSON validity | Nested field precision | Nested field recall | Nested field F1 | Exact response |
|---|---:|---:|---:|---:|---:|
| Original, 2 epochs | 100% | 41.7% | 30.7% | 35.4% | 32.0% |
| Extended, 3 epochs | 100% | 45.5% | 31.5% | 37.2% | 32.0% |

The extended adapter improves nested-field F1 by **1.8 percentage points** over the original adapter on this same small sample; exact-response match is unchanged. JSON validity is a format measure, not semantic accuracy. The diagnostic is too small to establish population accuracy or suitability for real candidate decisions. Resume Studio now runs five task-specific prompts aligned with fine-tuning rather than one all-in-one prompt. Review `evaluation_results/error_analysis.md` and expand the held-out evaluation before drawing broader conclusions. Category fairness is marked not evaluated because no category reached the five-example minimum. The separate candidate-ID-held-out job score check covered 981 candidates / 12,678 pairs: MAE 0.328 and Pearson correlation 0.190 against the dataset's own `skill_score` component; NDCG@5 against source `label_strength` was 0.906. These are agreement checks against derived labels, not independent ground truth. Precision@K is unavailable because all provided labels are positive.

See `datasets/download_report.json`, `datasets/processed/preprocessing_report.json`, `logs/training.log`, `logs/training_results.json`, `evaluation_results/metrics.json`, `evaluation_results/comparison.csv`, `evaluation_results/job_matching_metrics.json`, `evaluation_results/error_analysis.md`, `evaluation_results/hard_test_report.md`, `evaluation_results/hard_test_results.json`, `evaluation_results/hard_test_v2_hard_report.md`, `evaluation_results/hard_test_results_v2_hard.json`, `logs/training_results_v2_hard.json`, `evaluation_results/model_status.md`, `evaluation_results/fresh_validation_results.json` and `evaluation_results/fresh_validation_report.md` for the recorded run artifacts. Re-run with a larger `--max-samples` and token limit for a more informative comparison; the entire preserved test split remains untouched.
