# Deployment guide

## Recommended: one Hugging Face Space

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
