# Local security assessment — Resume Intelligence LLM

**Date:** 2026-11-27  
**Scope:** this project only, running on the local machine. No external systems, accounts or third parties were targeted. No destructive actions were taken; all test servers were stopped afterwards.

## Method

- Static review of `src/**/*.py`, `requirements.txt`, `config/`, `.streamlit/config.toml` and local model/adapter metadata.
- Secret scan for API keys, tokens, passwords and cloud credentials.
- `bandit` static analysis (2,720 lines of code; 0 high, 13 medium, 19 low findings).
- `pip-audit` against `requirements.txt` (17 known vulnerabilities in 5 packages).
- Dynamic HTTP probes of `src/application/web_app.py` using a stub harness that kept the real `Handler` code but replaced only the model/parser dependencies.
- Targeted review of prompt/HTML rendering, upload handling, file paths, deserialization and model loading.

## Confirmed findings

| # | Severity | Finding | Evidence | Impact | Recommended fix |
|---:|---|---|---|---|---|
| 1 | Medium | Loopback HTTP server does not validate the `Host` header | `GET /` with `Host: evil.example` returned `200` | DNS-rebinding page can reach the local API from a browser | Reject any request whose `Host` is not `127.0.0.1:8765`/`localhost:8765`; bind explicitly to loopback (already done) |
| 2 | Medium | No `Content-Type` enforcement and no CSRF defence on `POST /api/analyze` | JSON body sent as `text/plain` was accepted by the real handler | A malicious web page can silently trigger expensive model work in the victim's browser | Require `application/json`, check `Origin`, add a per-session CSRF token |
| 3 | Medium | Unsafe FAISS index deserialization | `src/rag/vector_store.py:10` calls `FAISS.load_local(..., allow_dangerous_deserialization=True)` | Anyone able to write `models/resume_faiss/index.pkl` gets arbitrary code execution when the index is loaded | Remove the flag, migrate to a non-pickle store, restrict directory permissions, and verify index ownership |
| 4 | Medium | 17 known dependency vulnerabilities (`pip-audit`) | `transformers` 4.57.6, `langchain` 0.3.30, `langchain-core` 0.3.86, `langchain-text-splitters` 0.3.11, `sentence-transformers` 4.1.0 | Includes RCE/file-write/SSRF advisories. Most affected APIs are **not used** by this project, but the versions are exposed if code expands | Upgrade to fixed releases where compatible; `transformers` fixes require a 5.x major upgrade that needs a code-compatibility review because `requirements.txt` currently pins `<5` |
| 5 | Low | Verbose exception text in HTTP responses | Malformed base64 returned `500 {"error": "Error: Only base64 data is allowed"}` | Leaks implementation details to local callers | Return a generic message; log details server-side |
| 6 | Low | Unbounded request concurrency and no per-request timeout | `ThreadingHTTPServer` with no worker cap; each request can trigger model load/generation | Local denial of service via many concurrent requests | Add a request queue/semaphore (e.g. 1–2 workers), timeouts and a global generation lock |
| 7 | Low | Unpinned remote model/embedding downloads | `src/rag/download_embeddings.py:6` and `load_model.py` fall back to Hub IDs without a revision; `download_model.py` and dataset downloads *are* revision-pinned | Supply-chain risk if a remote repo is compromised | Pin all downloads to a recorded commit SHA and verify file hashes |
| 8 | Low | Local JSON files are trusted path inputs | `models/active_adapter.json` controls `adapter_dir`; `config/*.yaml` controls output paths; `train.py` calls `tok.save_pretrained(output_dir)` | Any process able to write these files can redirect loads/writes | Validate that resolved paths stay inside the project tree |

## Controls that worked

- No hardcoded secrets or credentials were found in Python/config files.
- Uploads are limited to 15 MB, base64 is strictly validated, filenames are reduced to a basename, and only `.pdf`/`.docx` suffixes are accepted. Path traversal via the upload filename failed as expected.
- YAML is loaded with `yaml.safe_load`; no `eval`, `exec`, `shell=True`, SQL queries or `requests.get` on user URLs in runtime code.
- Streamlit output escapes user/model data with `html.escape` in the HTML-rendering paths; other output uses `st.write`/`st.dataframe`.
- The model receives fixed system/task prompts and has no tool or shell access. Prompt injection through resume text can affect the generated answer, but the tested paths treat model output as data rather than code.
- The local base model config and v2 adapter config contain no suspicious code-loading fields.

## Dependency advisory reachability

- `transformers` advisories cover malicious model configs/checkpoints, `Trainer._load_rng_state` with PyTorch < 2.6, and `save_pretrained` chat-template path traversal. This project loads a pinned local base model and torch 2.11 is installed; the `Trainer` issue is therefore not reachable here. `tok.save_pretrained` is used with a project-controlled output directory.
- `langchain` path traversal and `langchain-text-splitters` SSRF advisories concern file-search agents/URL splitters that this project does not call.
- `sentence-transformers` trust-guard bypass requires loading a model path/module supplied by an attacker; the project uses a fixed local path or a fixed Hub ID.
- These are **latent** risks, not proven exploitable paths in the current application.

## Test limitations

- The machine's Application Control policy blocked some native DLLs (`faiss`, `scipy`, `bitsandbytes`) during testing. A full FAISS destructor PoC and a full model inference prompt-injection run could not be completed reliably. Finding 3 is based on definitive source evidence rather than a completed payload execution.
- HTTP probes used a stub for the model/parser layer so that the actual request-handling code could be exercised without depending on blocked native libraries.
- This was a focused application/security review, not a full network penetration test or a formal code audit. No fuzzing of PDF/DOCX parser internals was performed beyond malformed-input error handling.

## Priority actions

1. Add `Host`/`Origin` validation and a JSON content-type check to `web_app.py`.
2. Remove `allow_dangerous_deserialization=True` from `FAISS.load_local`.
3. ~~Plan an upgrade path for the five vulnerable dependencies, especially the `transformers` 4.x → 5.x move.~~ **Done** — all five upgraded and audited clean (see "Remediation applied").
4. Add a bounded request queue and generic error responses.
5. Pin the embedding model revision and validate resolved path inputs.

## Remediation applied (2026-11-27)

- `src/application/web_app.py`: reject non-loopback `Host` headers and cross-origin `Origin` headers; require `application/json`, a per-process CSRF token in `X-CSRF-Token` (embedded in the served page and sent by its fetch call) on `POST /api/analyze`; serialize requests with a one-slot semaphore (5-second wait, then `429`); return a generic `500` body while logging exception details server-side.
- `src/rag/vector_store.py`: removed `allow_dangerous_deserialization=True`; load failures now raise a clear instruction to rebuild the index.
- `src/rag/download_embeddings.py`: pinned the embedding snapshot to recorded revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- `src/inference/finetuned_inference.py`: resolve base/adapter paths against the project root and reject resolved paths outside it before loading; existing relative pointers keep working. Added an optional cooperative `max_seconds` generation deadline via `StoppingCriteria`.
- `src/application/web_app.py` and `src/application/streamlit_app.py`: generation now has explicit per-action timeouts (90–120 seconds) in addition to the one-slot request queue.
- `src/training/load_model.py` and `src/training/train.py`: removed the unpinned Hugging Face Hub fallback. Training now requires the verified local base directory and refuses paths outside the project.
- Dependency stages 1 and 2 applied: `sentence-transformers==5.7.0`, `langchain==1.3.9`, `langchain-core==1.6.6`, `langchain-huggingface==1.3.0`, `langchain-text-splitters==1.1.2`, `python-dotenv>=1.0`, and `transformers==5.10.4` (non-yanked patch replacing the yanked 5.10.0) with `huggingface_hub>=1.5,<2`, `bitsandbytes>=0.46.1`, `peft>=0.21.2,<0.23` and `trl>=0.29.1,<0.30`.
- Final verification: `pip check`, `compileall`, import checks, CPU smoke construction, RAG import surface and active-adapter load/generation all pass; `pip-audit -r requirements.txt` reports **No known vulnerabilities found** (0 advisories, down from 17 across 5 packages). See `evaluation_results/dependency_upgrade_plan.md`.
