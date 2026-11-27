# Dependency upgrade plan — Resume Intelligence LLM

**Date:** 2026-11-27  
**Status:** research and staged rollout complete. All package upgrades described below were applied and verified on 2026-11-27; sections 1–6 document the original pre-upgrade analysis.  
**Scope:** the 17 `pip-audit` findings recorded in `evaluation_results/security_assessment.md` (5 packages).

## 1. Current state

`requirements.txt` (verbatim constraints relevant here):

| Package | Requirement pin | Installed version in the running environment |
|---|---|---|
| `torch` | `>=2.6` | `2.11.0+cu128` |
| `transformers` | `>=4.48,<5` | `4.57.6` |
| `huggingface_hub` | `>=0.27` | `0.36.2` |
| `peft` | `>=0.14` | `0.21.2` |
| `trl` | `>=0.15,<1` | `0.29.1` |
| `bitsandbytes` | `>=0.45` | `0.50.2` |
| `langchain` | `>=0.3,<1` | `0.3.30` |
| `langchain-community` | `>=0.3,<0.4` | `0.3.31` |
| `langchain-huggingface` | `>=0.1,<0.2` | `0.1.2` |
| `langchain-text-splitters` | `>=0.3,<0.4` | `0.3.11` |
| `sentence-transformers` | `>=3.3,<5` | `4.1.0` |

Python in the running environment: **3.12.14**; `tokenizers` 0.22.2, `datasets` 5.0.1, `accelerate` 1.15.0, `langsmith` 0.14.16.

Source: `pip index versions` / `pip list` (read-only) plus installed package metadata. No project virtualenv was available on PATH; the versions above come from the environment that reports the same installed versions as the security assessment.

## 2. Advisory inventory (OSV/PyPI, queried read-only)

OSV currently returns 11 distinct CVEs for these five installed versions; the "17" in the assessment counts advisory aliases/duplicates. All affected APIs are latent, not reachable in the current code (see `security_assessment.md`, "Dependency advisory reachability").

| Package / installed version | Advisory (CVE / GHSA) | Fixed in | Relevance to this code |
|---|---|---|---|
| transformers 4.57.6 | CVE-2025-14929 | 5.0.0 | — |
| | CVE-2026-1839 / GHSA-69w3-r845-3855 (`Trainer` RCE, only PyTorch < 2.6) | 5.0.0rc3 / 5.0.0 | Not reachable: torch 2.11 |
| | CVE-2026-4372 / GHSA-29pf-2h5f-8g72 (RCE) | 5.3.0 | — |
| | CVE-2026-5241 / GHSA-fgcw-684q-jj6r (LightGlue load path RCE) | 5.5.0 | Model not used |
| | CVE-2026-80047 / GHSA-x9r9-c232-4q39 (custom generation code downloaded before trust consent) | > 5.8.1 (i.e. 5.9.0+) | Fixed local model; still worth clearing |
| | CVE-2026-9856 / GHSA-xrqw-3rrv-vx5w (`save_pretrained` chat-template path traversal) | 5.10.0 | `tok.save_pretrained` uses a project-controlled dir |
| langchain 0.3.30 | CVE-2026-55443 / GHSA-gr75-jv2w-4656 (path traversal / sandbox escape in file-search middleware) | 1.3.9 (also 1.4.6 branch) | Package is not imported directly |
| langchain-core 0.3.86 | CVE-2026-26013 / GHSA-2g6r-c272-w58r (SSRF via `image_url` token counting) | 1.2.11 | Not used |
| | CVE-2026-34070 / GHSA-qh6h-p6c9-ff54 (legacy `load_prompt` path traversal) | 1.2.22 | Not used; note the "0.3.86 backport" release note does **not** clear the advisory in OSV/GHSA |
| langchain-text-splitters 0.3.11 | CVE-2026-41481 / GHSA-fv5p-p927-qmxr (URL splitter SSRF redirect bypass) | 1.1.2 | Only `RecursiveCharacterTextSplitter` is used |
| sentence-transformers 4.1.0 | CVE-2026-68770 / GHSA-jhr6-gm9c-rqjv (`trust_remote_code=False` bypass for local model paths) | 5.6.0 | Fixed local path / pinned Hub revision |

OSV advisory queries for `transformers==5.10.0`, `langchain==1.3.9`, `langchain-core==1.6.6`, `langchain-text-splitters==1.1.2` and `sentence-transformers==5.7.0` all return **zero** vulnerabilities.

## 3. Why no immediate pin change

1. **There is no non-major fixed version for any of the five packages.** `0.3.86`, `0.3.30`, `0.3.11`, `4.1.0` and `4.57.6` are the last releases in their current major/minor lines, and every fix lands in a new major line (`langchain`/`core`/text-splitters 1.x, `sentence-transformers` 5.x, `transformers` 5.x). The "non-major fix first" stage therefore does not exist as such.
2. A complete fix is a **coordinated major upgrade**: `langchain-core` 1.x conflicts with `langchain-huggingface` 0.1.x (`langchain-core>=0.3.15,<0.4`), and `transformers` 5.x needs `huggingface_hub>=1.5,<2` plus `sentence-transformers` 5.x.
3. The GPU training job is running and no install/import/GPU validation is possible here. Changing pins now could cause a re-resolve that breaks the active job. **Recommendation: apply the staged pins only after the job finishes and a full backup of `requirements.txt` is kept.**

## 4. Compatibility analysis of the candidate pins

### 4.1 transformers 4.x → 5.x (the risky part)

Checked against the official v5 migration guide and the v5.10.0 source:

- `AutoModelForCausalLM`, `AutoTokenizer`, `BitsAndBytesConfig`, `TrainingArguments`, `TrainerCallback`, `Trainer`, `PeftModel`, `SFTTrainer`/`SFTConfig` all still exist. The code's use of `quantization_config=...` is the supported pattern; v5 only removes the legacy top-level `load_in_4bit`/`load_in_8bit` arguments (not used here).
- `torch_dtype=` is still accepted in 5.10.0 as a backward-compatible alias for `dtype=` (emits a deprecation warning). `train.py`, `load_model.py` and `finetuned_inference.py` can stay as-is for now.
- `warmup_ratio=` is **deprecated but still accepted in 5.10.0** (it maps to `warmup_steps`); it is removed in later 5.x releases. `trl` 0.29.1's `SFTConfig` inherits this field, so `train.py` and `finetune_hard_cases.py` keep working on 5.10.0.
- Default model dtype becomes `auto`; all code paths pass an explicit dtype, so behaviour is unchanged.
- `safe_serialization=` was removed from `save_pretrained`; the code does not pass it.
- `transformers==5.10.0` metadata: Python `>=3.10`, `huggingface-hub>=1.5,<2`, `tokenizers>=0.22,<=0.23.0`, torch `>=2.4` (extras). The installed `tokenizers` 0.22.2 and torch 2.11 satisfy this; `huggingface_hub` must move from 0.36.2 to 1.5.x–1.x.
- v5 release notes raise the bitsandbytes floor to 0.46.1; installed 0.50.2 satisfies it.
- `trl` 0.29.1 declares only `transformers>=4.56.2` (no upper bound in the base install), and its transformers imports (`AutoConfig`, `BitsAndBytesConfig`, `Trainer`, `TrainingArguments`, `is_peft_available` from `transformers.utils`, `GenericForSequenceClassification` from `transformers.modeling_layers`, `_BaseAutoModelClass`) are present in 5.10.0. `peft` 0.21.2's transformers imports (`BloomPreTrainedModel` is available via the lazy model import structure; `HybridCache` is only imported lazily inside a Gemma-specific function) are also present. Runtime SFT/QLoRA behaviour still needs the smoke tests below.

**Conclusion:** `transformers==5.10.0` is the lowest 5.x that clears every advisory while remaining source-compatible with this code. The latest `5.24.1` does **not** work unchanged because `warmup_ratio` is gone; it is deliberately deferred.

### 4.2 langchain family

- `langchain==1.3.9` requires `langchain-core>=1.4.6,<2` and `langgraph>=1.2.4,<1.3`.
- `langchain-text-splitters==1.1.2` requires `langchain-core>=1.2.31,<2`.
- `langchain-huggingface==1.3.0` requires `langchain-core>=1.6.6,<2`, `huggingface-hub>=0.33.4`, `tokenizers>=0.19.1`; it no longer requires `sentence-transformers` as a base dependency (the project installs it directly, so `HuggingFaceEmbeddings` still finds it). It needs Python >=3.11 (we have 3.12).
- `langchain-community==0.3.31` (already installed, no advisories) declares `langchain-core<2.0.0` and `langchain<2.0.0`, so it is compatible with the 1.x core/langchain above. Its `FAISS`, `PyPDFLoader` and `Docx2txtLoader` import paths must be re-verified after upgrade (test below). Upgrading it to 0.4.2 (which adds `langchain-classic`) is **not** needed to clear any advisory and is deferred.
- `langchain-core==1.6.6` requires `langsmith>=0.3.45,<1` (installed 0.14.16 is fine) and adds `langchain-protocol>=0.0.17`.

The project only uses `langchain_core.documents.Document`, `langchain_community` loaders/FAISS, `RecursiveCharacterTextSplitter` and `HuggingFaceEmbeddings`; it never imports `langchain` itself. The langchain advisory is therefore not reachable, but upgrading keeps `pip-audit` clean.

### 4.3 sentence-transformers

`sentence-transformers==5.7.0` requires `transformers>=4.41,<6`, `tokenizers>=0.19`, `huggingface-hub>=0.23`, torch>=1.11. It can be installed **independently** while transformers is still 4.57.6, so it is the lowest-risk advisory fix. `SentenceTransformer` / `encode()` usage in `HuggingFaceEmbeddings` is unchanged; the model is a fixed local path/pinned Hub revision.

## 5. Recommended staged rollout (after the GPU job ends)

Work from a copy/backup of `requirements.txt`, one stage at a time, running section 6 after each stage.

### Stage 1a — sentence-transformers only (lowest risk, CPU/RAG path)

```text
sentence-transformers==5.7.0
```
Keep `transformers>=4.48,<5` for this stage. Clears CVE-2026-68770.

### Stage 1b — langchain family (RAG path, CPU)

```text
langchain==1.3.9
langchain-core==1.6.6
langchain-text-splitters==1.1.2
langchain-huggingface==1.3.0
langchain-community==0.3.31     # unchanged installed version; keep >=0.3,<0.4
```
Clears CVE-2026-55443, CVE-2026-26013, CVE-2026-34070 and CVE-2026-41481. This stage adds `langgraph` and `langchain-protocol` transitively.

### Stage 2 — transformers major (training/inference path; applied after GPU work)

```text
transformers==5.10.4
huggingface_hub>=1.5,<2         # raise from >=0.27
bitsandbytes>=0.46.1            # raise from >=0.45
sentence-transformers==5.7.0    # from Stage 1a
peft>=0.21.2,<0.23              # optional tightening of current >=0.14
trl>=0.29.1,<0.30               # optional tightening of current >=0.15,<1
```
Clears all remaining transformers advisories. `5.10.4` is used because the originally researched `5.10.0` is yanked upstream. Do not combine with `transformers>=5.24`; that would require source edits (`warmup_ratio` → `warmup_steps`, `torch_dtype` → `dtype`) which are outside this task's allowed edits.

If any stage fails its checks, revert that stage's lines and re-run `python -m pip check`.

## 6. Verification commands (run later, with the project's interpreter)

Activate the environment that runs the GPU job first. All commands are read-only with respect to source and model weights.

```powershell
# 1. dependency graph
python -m pip check
python -m pip show transformers langchain langchain-core langchain-text-splitters langchain-community langchain-huggingface sentence-transformers peft trl torch huggingface_hub

# 2. source compiles
python -m compileall -q src

# 3. imports actually resolve (no GPU, no model load)
python -c "import torch, transformers, peft, trl, sentence_transformers, langchain_core, langchain_community, langchain_text_splitters, langchain_huggingface; from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, TrainerCallback; from trl import SFTConfig, SFTTrainer; from peft import PeftModel, prepare_model_for_kbit_training; print('imports ok', transformers.__version__)"

# 4. tiny CPU-only construction smoke test (random weights, no dataset, no training, no generation)
python -c "import torch; from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig; from trl import SFTConfig; q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16); a=SFTConfig(output_dir='.tmp_smoke',warmup_ratio=0.1,max_length=128,dataset_text_field='text',fp16=False,bf16=False,report_to='none'); c=AutoConfig.for_model('gpt2',n_layer=1,n_head=2,n_embd=32,vocab_size=128); m=AutoModelForCausalLM.from_config(c); print('smoke ok:',type(m).__name__, 'warmup_steps=', a.warmup_steps)"

# 5. RAG import surface used by this project (no embedding/download)
python -c "from langchain_core.documents import Document; from langchain_community.vectorstores import FAISS; from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader; from langchain_text_splitters import RecursiveCharacterTextSplitter; from langchain_huggingface import HuggingFaceEmbeddings; from src.rag.embeddings import get_embeddings; print('rag imports ok')"

# 6. optional: re-audit when pip-audit is available in the project environment
python -m pip_audit -r requirements.txt
```

Step 4 is expected to print a deprecation warning for `warmup_ratio` on transformers 5.10.4; that is acceptable. A `TypeError` there means the installed transformers is too new (e.g. 5.24.x) and the pin must be lowered to 5.10.4.

## 7. Applied progress (2026-11-27)

- `requirements.txt` now pins `sentence-transformers==5.7.0`, `langchain==1.3.9`, `langchain-core==1.6.6`, `langchain-huggingface==1.3.0` and `langchain-text-splitters==1.1.2`.
- Added `python-dotenv>=1.0` because the upgraded `langgraph`/`langchain` stack exposes a `pydantic-settings` dependency that requires it.
- Installed those packages and verified `pip check` → **No broken requirements found**, RAG import surface → **ok**, and `compileall -q src` → **exit 0**.
- At stage 1, `pip-audit -r requirements.txt` reported **9 advisories in 1 package** (`transformers` only), down from the original 17 across 5 packages; stage 2 later cleared the remainder.
- The training stack (`transformers`, `huggingface_hub`, `bitsandbytes`) was intentionally unchanged while the GPU job ran.

### Stage 2 applied (2026-11-27, after training and evaluation finished)

- Installed `transformers==5.10.4`, `huggingface_hub==1.33.0`, `bitsandbytes==0.50.2`, `peft==0.21.2` and `trl==0.29.1`.
- `transformers==5.10.0` (the originally researched pin) was found to be **yanked** upstream; the non-yanked patch `5.10.4` was installed instead. It still accepts `warmup_ratio` and passes the same smoke test.
- Verification: `pip check` → **No broken requirements found**; `compileall -q src` → **exit 0**; all import checks → **ok** (`transformers 5.10.4`, `trl 0.29.1`, `peft 0.21.2`); CPU smoke construction with `SFTConfig(warmup_ratio=0.1)` → **ok**; RAG import surface → **ok**; active v2 adapter load + short greedy generation → **ok**.
- `pip-audit -r requirements.txt` → **No known vulnerabilities found** (0 advisories, down from 17 across 5 packages).
- The only remaining warnings are benign deprecations (`torch_dtype`, `warmup_ratio`) and the optional `triton` notice; none are errors.

## 8. Deliberately deferred

| Upgrade | Reason |
|---|---|
| `transformers>=5.24.1` (latest) | `warmup_ratio` removed from `TrainingArguments`/`SFTConfig`; needs `src/training/train.py` and `src/training/finetune_hard_cases.py` edits plus higher `huggingface_hub`/`tokenizers` floors. Source edits are outside the current task. |
| `transformers==5.10.0` (originally researched pin) | Yanked upstream; replaced with the non-yanked `5.10.4` patch, which clears the same advisories and passes the same compatibility checks. |
| `langchain-community==0.4.2` / `langchain-classic` | Not needed to clear any advisory; moves loader/vectorstore import paths and would require broader RAG validation. |
| `langchain==1.4.6` branch | 1.3.9 clears the same advisory with fewer changes. |
| Immediate `requirements.txt` change during the GPU job | Was deferred while training ran; all pins were applied and verified after training (see section 7). |
