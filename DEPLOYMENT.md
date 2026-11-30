# Deployment guide

## Current setup: Streamlit Cloud UI + laptop model through a Cloudflare tunnel

The Streamlit page runs on Streamlit Community Cloud. It sends generation requests to a
small FastAPI service on your laptop, exposed over an encrypted Cloudflare quick tunnel.
No model weights are uploaded anywhere, and no third-party model API is used.

**Live app:** <https://resume-intelligence-llm.streamlit.app/> — deployed from the public
`Jack-ksrct/Resume_Intelligence` repo, branch `main`, main file
`src/application/streamlit_app.py`. Streamlit Community Cloud can only see public repos;
no tokens, model weights or datasets are committed to this repo.

```text
Browser → Streamlit Cloud (UI only)
              │  HTTPS + bearer token
              ▼
        Cloudflare quick tunnel → laptop 127.0.0.1:8000
                                      └─ v2 QLoRA model + embedding retriever
```

### 1. Run the model service on the laptop

```powershell
pip install -r requirements-laptop.txt
python model_server.py
```

`MODEL_API_TOKEN` is read from `.env` (already generated there). The service binds only to
`127.0.0.1:8000` and refuses to start without the token. It always loads the active v2
adapter from `models/qlora_adapter_v2`; it ignores `MODEL_API_URL` and `HF_MODEL_ID` so it
cannot accidentally call itself or a hosted model.

### 2. Expose it through Cloudflare

```powershell
cloudflared tunnel --url http://127.0.0.1:8000
```

Copy the printed `https://…trycloudflare.com` URL. Quick tunnel URLs are temporary and
change every time the tunnel restarts.

### 3. Deploy the UI to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to <https://share.streamlit.io/>, sign in with GitHub, and create a new app:
   - repository: `Jack-ksrct/Resume_Intelligence`
   - branch: `main`
   - main file: `src/application/streamlit_app.py`
3. In **Advanced settings → Secrets**, add:

```toml
MODEL_API_URL = "https://<your-tunnel>.trycloudflare.com"
MODEL_API_TOKEN = "<value from .env>"
```

4. Deploy. The root `requirements.txt` installs only the light cloud UI stack.
5. The app entrypoint adds the project root to `sys.path`; Streamlit Cloud otherwise runs
   the script with only `src/application` on the path, which breaks `from src...` imports.

### 4. Verify

1. Open the Streamlit Cloud URL.
2. Upload `evaluation_results/live_test/live_test_resume.docx` in **Resume studio** and
   click **Analyze my resume**. Skills, education, experience and certifications should
   appear, all guarded against the uploaded text.
3. Try **Ask your resume** with “Which projects mention Python?”.
4. In **Job compatibility**, paste the backend-engineer brief and confirm the grounded
   suggestions appear below 90% overlap.

### Important notes

- The uploaded file is parsed by Streamlit Cloud; the extracted resume text is sent to
  your own laptop. The UI says this explicitly rather than claiming everything is local.
- `/generate` and `/answer` require the bearer token; `/health` is public and reveals only
  readiness and the active adapter name.
- The laptop must stay awake with both `model_server.py` and the tunnel running. If either
  stops, the cloud UI shows a clear connection error.
- If the quick tunnel restarts, its URL changes. Update the `MODEL_API_URL` secret in
  Streamlit Cloud (Manage app → ⋯ → Settings → Secrets) and the app redeploys automatically.
  A stale URL makes the cloud app raise a DNS error; the UI now shows a clear
  "laptop model service is unreachable" message instead of crashing the whole page.
- Verified live: resume upload and all five guarded profile sections render, and
  **Ask your resume** returns an answer with retrieved evidence through the tunnel.
- Current tunnel URL (2026-11-30 detached restart): `https://sen-belly-hypothesis-relay.trycloudflare.com`.
- The skill guard rejects education/institution rows, glued PDF text and contact details,
  and treats `Languages: Python, C, Java` as technical skills rather than spoken languages.
  Real spoken languages (with or without proficiency) are preserved.
- Retrieval answers are checked against the retrieved sentences: if the model refuses while
  the passages contain the question's terms, the UI quotes those exact resume sentences
  instead of showing "Not found".
- Job compatibility with no detectable job skills shows a clear notice instead of an empty
  "below 90%" suggestion panel. The evidence summary is deterministic: it reports only
  detected terms, role overlap and exact resume sentences; it never invents job duties or
  recalculates the score.
- Error-path regressions in `tests/test_error_paths.py` cover malformed JSON and schema
  values, prompt injection, authorization, loopback Host/Origin checks, network failures,
  prompt truncation, empty uploads, malformed base64 and empty job briefs. An empty resume
  or question now returns "Not found" instead of a server error, malformed upload data is a
  400, and instruction-like lines are never quoted as answers.
- Deterministic regressions: `python -m unittest discover -s tests`.
- With `MODEL_API_URL` unset, running Streamlit locally uses the original local model path
  unchanged.

## Alternative: one Hugging Face Space

This is the easiest and safest option for the semester project: the Streamlit UI and the model run in the same Hugging Face Space. The Space provides HTTPS, so you do not need ngrok, a custom API, CORS rules, or an exposed laptop.

```text
Browser → Hugging Face Space
          ├─ Streamlit UI
          └─ jack-p-0607/resume_intelligence_llm
```

The Hugging Face model repo currently contains **source code only**. Before the Space can answer anything, you must either upload merged weights to that repo, or switch the loader to adapter mode with the base model plus `qlora_adapter_v2`.

## 1. Create the Space

1. Go to <https://huggingface.co/new-space>.
2. Owner: `jack-p-0607`.
3. Name it, for example, `resume-intelligence`.
4. Select **Streamlit** as the SDK if it is offered.
5. Select a **GPU** hardware tier. A free CPU Space is not suitable for Qwen2.5 4-bit inference.
6. Connect the GitHub repository or upload the project files.

If Hugging Face asks for the app file, use:

```text
src/application/streamlit_app.py
```

If the Space needs README front matter, use this at the top of the Space README:

```yaml
---
title: Resume Intelligence
emoji: 📄
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.40.0
python_version: 3.11
app_file: src/application/streamlit_app.py
pinned: false
---

# Resume Intelligence
```

### Current account limitation

An API check with the provided token showed that this account was **not offered the Streamlit SDK**, and creating a Docker/Gradio Space returned `402 Payment Required`. That means a hosted Space currently requires Hugging Face PRO/billing. Until then, use the local app or a tunnel for the semester demo.

## 2. Add Space Secrets

In the Space settings, add:

```text
HF_MODEL_ID = jack-p-0607/resume_intelligence_llm
```

If the model repository is private, also add:

```text
HF_TOKEN = hf_...
```

The token only needs read access to that model. Optional:

```text
HF_MODEL_REVISION = <commit-sha-or-branch>
HF_BASE_MODEL_ID = Qwen/Qwen2.5-1.5B-Instruct
```

`HF_BASE_MODEL_ID` is only a tokenizer fallback. Never put the token directly in source code or in the GitHub repository.

## 3. What the code does

With `HF_MODEL_ID` set, `src/inference/finetuned_inference.py` loads the merged model directly from Hugging Face using the same NF4 4-bit configuration as the local app.

With `HF_MODEL_ID` unset, the local path remains unchanged:

```text
models/base/Qwen2.5-1.5B-Instruct + models/qlora_adapter_v2
```

This means the same code works locally and in the cloud.

## 4. Verify

1. Wait for the Space build to finish.
2. Open the Space URL.
3. Upload `evaluation_results/live_test/live_test_resume.docx`.
4. Click **Add a resume** / analyze.
5. Check skills, education, experience, and certifications.
6. Open **Job compatibility** and paste:

```text
Backend engineer using Python, FastAPI, SQL and Docker. Nice to have Rust and Kubernetes.
```

7. Confirm the grounded suggestions appear below 90% overlap.

## Important notes

- The GitHub repo intentionally has no model weights. The Space downloads them from Hugging Face.
- If the Space is public, use only dummy resumes. For real resumes, make the Space private and add access control.
- Cold start can take a few minutes because the model is downloaded and loaded at startup.
- Do not deploy only the GitHub repo; it cannot run without `HF_MODEL_ID` or the local model files.
- Streamlit Community Cloud is not recommended for this model because it has no suitable GPU for 4-bit QLoRA inference.
