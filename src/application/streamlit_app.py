"""Streamlit dashboard for the local Resume Intelligence QLoRA project."""
import base64
import json
import html
import os
import sys
import tempfile
from pathlib import Path

# Streamlit Cloud executes the script with src/application on sys.path, not the
# project root. Add the root so `src.*` imports resolve the same way as locally.
ROOT_PATH = Path(__file__).resolve().parents[2]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

import streamlit as st

from src.inference.finetuned_inference import generate, load_finetuned
from src.inference.profile_analysis import analyze_resume
from src.matching.job_matcher import build_improvement_suggestions, match
from src.matching.skill_matcher import extract_skills
from src.rag.document_loader import load_document

ROOT = Path(__file__).resolve().parents[2]
TRAINING_RESULTS = ROOT / "logs" / "training_results.json"
TRAINING_RESULTS_V2_HARD = ROOT / "logs" / "training_results_v2_hard.json"
TRAINING_RESULTS_V3 = ROOT / "logs" / "training_results_v3.json"
EVAL_RESULTS = ROOT / "evaluation_results" / "metrics.json"
TASK_EVAL_RESULTS = ROOT / "evaluation_results" / "qlora_v2_task_aligned_diagnostic.json"
ADAPTER_COMPARISON = ROOT / "evaluation_results" / "adapter_comparison.json"
ACTIVE_ADAPTER_FILE = ROOT / "models" / "active_adapter.json"
HARD_RESULTS = ROOT / "evaluation_results" / "hard_test_results.json"
HARD_RESULTS_V2_HARD = ROOT / "evaluation_results" / "hard_test_results_v2_hard.json"
V3_ADAPTER_DIR = ROOT / "models" / "qlora_adapter_v3"
LOGO = ROOT / "assets" / "logo_small.png"
if not LOGO.exists():
    LOGO = ROOT / "logo.png"
PAGE_ICON = str(LOGO) if LOGO.exists() else "✦"

st.set_page_config(page_title="Resume Intelligence", page_icon=PAGE_ICON, layout="wide", initial_sidebar_state="expanded")

# Streamlit Cloud injects secrets through st.secrets; local runs use environment variables.
try:
    for _key in ("MODEL_API_URL", "MODEL_API_TOKEN", "REMOTE_TOKENIZER_MODEL"):
        if _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass

st.markdown("""
<style>
:root{--navy:#101a35;--blue:#536dfe;--teal:#21c7a8;--ink:#17233d;--muted:#71809a;--line:#e4eaf3;--paper:#fff}
html,body,[class*="css"]{font-family:'DM Sans',system-ui,sans-serif}
.stApp{background:radial-gradient(ellipse at 72% 0%,#e8edff 0,transparent 34%),#f4f7fc;color:var(--ink)}
[data-testid="stHeader"]{background:transparent}
[data-testid="stMain"],[data-testid="stColumn"]{min-width:0}
.block-container{max-width:1440px;padding:2rem 2.2rem 3rem}

/* Sidebar: deeper surface, card-style navigation, readable status block */
[data-testid="stSidebar"]{background:radial-gradient(circle at 18% 0%,#253774 0,transparent 42%),linear-gradient(180deg,#101a35 0%,#17254d 62%,#101a35 100%);border-right:1px solid #2b3c6b;box-shadow:8px 0 28px #0b143033}
[data-testid="stSidebar"] *{color:#eef3ff}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section{background:#ffffff10;border-color:#ffffff36}
[data-testid="stSidebar"] [data-testid="stFileUploader"] small{color:#bdc8e1!important}
[data-testid="stSidebar"] hr{border-color:#ffffff1f}
.side-intro{padding:4px 4px 18px;border-bottom:1px solid #ffffff14;margin-bottom:16px}
.side-intro-title{font:750 13px Manrope,sans-serif;color:#f2f5ff;margin-bottom:5px}
.side-intro-copy{font-size:11px;line-height:1.5;color:#9fb0dd}
.side-nav-label{font-size:10px;letter-spacing:.16em;text-transform:uppercase;color:#8395ca;font-weight:800;margin:0 4px 8px}
[data-testid="stSidebar"] [data-testid="stRadioOption"]{display:flex;align-items:center;gap:11px;padding:11px 13px;margin:5px 2px;border-radius:12px;border:1px solid #ffffff12;background:#ffffff08;color:#d7e0fa!important;font-size:13px;font-weight:650;transition:background .18s,border-color .18s,transform .18s}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover{background:#ffffff12;border-color:#ffffff2b;transform:translateX(2px)}
[data-testid="stSidebar"] [data-testid="stRadioOption"]::before{content:"◦";width:20px;height:20px;display:grid;place-items:center;border-radius:7px;background:#ffffff0d;color:#9fb0dd;font-size:14px;line-height:1}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input[value="0"])::before{content:"⌂"}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input[value="1"])::before{content:"✦"}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input[value="2"])::before{content:"◎"}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input[value="3"])::before{content:"ⓘ"}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]{background:linear-gradient(110deg,#536dfe33,#8b5cf633);border-color:#8795ff70;color:#fff!important;box-shadow:inset 3px 0 0 #8795ff}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]::before{background:#8795ff33;color:#cbd4ff}
[data-testid="stSidebar"] [data-baseweb="radio"] div[aria-checked="true"]{border-color:#8795ff!important;background:#8795ff!important}
.side-status{padding:14px;border-radius:14px;background:#ffffff0a;border:1px solid #ffffff14;margin-top:10px}
.side-status-row{display:flex;align-items:center;gap:11px}
.side-dot{width:9px;height:9px;border-radius:50%;background:#21c7a8;box-shadow:0 0 0 5px #21c7a822;flex:0 0 auto}
.side-status-label{font-size:10px;letter-spacing:.14em;text-transform:uppercase;color:#9fb0dd;font-weight:800}
.side-status-value{font-size:12px;font-weight:700;color:#f2f5ff;margin-top:3px}
.side-status-foot{margin-top:12px;padding-top:10px;border-top:1px solid #ffffff12;font-size:10px;color:#98a8d6;line-height:1.5;overflow-wrap:anywhere}
[data-testid="stSidebarCollapseButton"],[data-testid="stSidebarCollapsedControl"]{color:#f5f7ff!important;background:#ffffff12!important;border:1px solid #ffffff2b!important;border-radius:10px!important;min-width:36px;min-height:36px}
[data-testid="stSidebarCollapseButton"] span[data-testid="stIconMaterial"],[data-testid="stSidebarCollapsedControl"] span[data-testid="stIconMaterial"]{font-size:0!important;color:transparent!important}
[data-testid="stSidebarCollapseButton"] span[data-testid="stIconMaterial"]::after{content:"‹";font:600 24px/1 system-ui;color:#f5f7ff}
[data-testid="stSidebarCollapsedControl"] span[data-testid="stIconMaterial"]::after{content:"›";font:600 24px/1 system-ui;color:#f5f7ff}

h1,h2,h3{font-family:'Manrope','DM Sans',sans-serif;letter-spacing:-.035em;color:#13213d}
.brand{display:flex;align-items:center;gap:12px;padding:7px 4px 22px}
.brand-logo{padding:2px 4px 20px}
.brand-logo img{display:block;width:260px;max-width:100%;height:auto;mix-blend-mode:multiply}
.brand-mark{width:42px;height:42px;border-radius:14px;background:linear-gradient(145deg,#647cff,#8b5cf6);display:grid;place-items:center;font-size:21px;font-weight:800;box-shadow:0 8px 22px #536dfe66}
.brand-name{font:800 17px Manrope,sans-serif;line-height:1.15}.brand-sub{font-size:11px;color:#9baad0;margin-top:4px;letter-spacing:.08em;text-transform:uppercase}
.eyebrow{font-size:11px;letter-spacing:.16em;text-transform:uppercase;font-weight:700;color:#6275f5;margin:0 0 9px}
.title-block{display:flex;align-items:flex-start;justify-content:space-between;gap:24px;flex-wrap:wrap;margin-bottom:14px}
.title-copy{flex:1 1 420px;min-width:0}
.title-side{flex:0 0 auto;padding-top:4px}
.hero-title{font:800 clamp(28px,3.2vw,45px)/1.13 Manrope,sans-serif;letter-spacing:-.055em;color:#14213c;margin:0 0 12px}
.hero-copy{font-size:16px;color:#70809c;max-width:680px;line-height:1.65}
.status-pill{display:inline-flex;align-items:center;gap:8px;padding:7px 11px;background:#e9fbf6;border:1px solid #c9f1e5;color:#12866d;border-radius:999px;font-size:11px;font-weight:700;line-height:1.2;white-space:nowrap}
.status-dot{width:7px;height:7px;background:#1bb995;border-radius:50%;box-shadow:0 0 0 4px #1bb99522;flex:0 0 auto}
.metrics-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:2px 0}
.feature-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.step-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.step-card{background:#fff;border:1px solid #e4eaf3;border-radius:16px;padding:18px;min-height:132px;box-shadow:0 8px 24px #233b6408}
.step-number{width:28px;height:28px;border-radius:9px;background:#eef2ff;color:#536dfe;display:grid;place-items:center;font:800 13px Manrope,sans-serif}
.step-title{font:750 15px Manrope,sans-serif;color:#1a2948;margin-top:11px}
.step-copy{font-size:12px;color:#8491a8;line-height:1.55;margin-top:6px}
.trust-strip{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:16px}
.trust-item{background:#f8faff;border:1px solid #e6eaf4;border-radius:14px;padding:14px;font-size:12px;color:#5f6f8c;line-height:1.5}
.trust-item b{display:block;color:#1a2948;font-size:13px;margin-bottom:3px}
.metric-card{background:#fff;border:1px solid #e4eaf3;border-radius:16px;padding:16px;min-height:104px;box-shadow:0 8px 28px #233b6408;overflow-wrap:anywhere}
.metric-label{font-size:11px;color:#8290a8;font-weight:600}.metric-value{font:800 clamp(19px,2vw,25px)/1.15 Manrope,sans-serif;color:#1a2948;margin-top:8px}.metric-note{font-size:10px;color:#9aa5b7;margin-top:4px;line-height:1.4}
.section-title{font:750 19px Manrope,sans-serif;color:#1b2946;margin:2px 0 4px}.section-copy{font-size:13px;color:#8491a8;margin-bottom:14px}
.soft-card{background:linear-gradient(145deg,#fff,#f9faff);border:1px solid #e6eaf4;border-radius:18px;padding:21px;box-shadow:0 12px 34px #1a2e5809}
.feature-icon{font-size:20px;color:#536dfe}.feature-title{font:700 15px Manrope,sans-serif;color:#1a2948;margin-top:13px}.feature-copy{font-size:12px;color:#8591a8;line-height:1.55;margin-top:6px}
.mini-kicker{font-size:11px;letter-spacing:.11em;text-transform:uppercase;font-weight:700;color:#7584a1}
.match-hero{background:linear-gradient(120deg,#152349 0%,#354dd1 58%,#6258e9 100%);border-radius:22px;padding:30px 32px;color:#fff;box-shadow:0 18px 40px #273d9c28;margin-bottom:22px}
.match-hero .eyebrow{color:#c6d2ff}.match-hero h1{color:#fff;font:800 clamp(28px,3.4vw,42px)/1.12 Manrope,sans-serif;letter-spacing:-.05em;margin:0 0 10px}.match-hero p{color:#e1e7ff;font-size:15px;max-width:680px;margin:0;line-height:1.6}
.resume-chip{background:#eef2ff;border:1px solid #dce4ff;border-radius:12px;padding:13px 16px;color:#394b9b;font-size:13px;font-weight:650;margin-bottom:18px;overflow-wrap:anywhere}
.match-pane{background:#fff;border:1px solid #e4eaf3;border-radius:16px;padding:19px 21px;min-height:138px}
.improvement-pane{background:linear-gradient(120deg,#fffaf0,#fff);border:1px solid #f0d9a8;border-radius:16px;padding:19px 21px;margin-top:18px}
.improvement-pane .eyebrow{color:#9a6b16}
div.stButton>button{border-radius:11px;border:0;background:linear-gradient(110deg,#536dfe,#7359ec);color:white;font-weight:700;padding:.62rem 1.15rem;box-shadow:0 7px 18px #536dfe30;transition:transform .15s,box-shadow .15s}
div.stButton>button:hover{color:white;transform:translateY(-1px);box-shadow:0 10px 24px #536dfe45}
[data-testid="stFileUploader"] section{background:#fbfcff;border:1.5px dashed #bbc7de;border-radius:14px}
[data-testid="stMetric"]{background:white;padding:16px;border:1px solid var(--line);border-radius:14px;color:#17233d!important}
[data-testid="stMetric"] *{color:#17233d!important}
[data-testid="stMetricLabel"]{color:#71809a!important}
[data-testid="stCode"]{border-radius:14px}
.stAlert{border-radius:12px}
[data-testid="stDataFrame"]{overflow-x:auto}
.profile-summary{background:linear-gradient(135deg,#eef2ff,#f8faff);border:1px solid #dfe6ff;border-left:4px solid #6675f5;border-radius:14px;padding:17px 19px;margin:12px 0 20px;color:#233454;line-height:1.65}
.profile-section-title{font:750 15px Manrope,sans-serif;color:#1b2946;margin:18px 0 9px}
.profile-field-label{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:#8491a8;font-weight:750;margin:0 0 5px}
.profile-value{font-size:14px;color:#273652;line-height:1.6;overflow-wrap:anywhere}
.profile-chip{display:inline-block;background:#f0f3ff;border:1px solid #dfe5fb;color:#4256a5;border-radius:999px;padding:5px 10px;margin:3px 5px 3px 0;font-size:12px;font-weight:650}
.profile-record-title{font:750 14px Manrope,sans-serif;color:#1b2946;margin-bottom:4px}
.profile-record-meta{font-size:12px;color:#71809a;margin-bottom:8px}
.skill-map{margin-top:18px}
.skill-map-hub{width:max-content;max-width:100%;margin:0 auto;background:linear-gradient(115deg,#18284d,#536dfe);border-radius:16px;padding:13px 22px;color:#fff;text-align:center;box-shadow:0 10px 25px #536dfe30;font:750 14px Manrope,sans-serif}
.skill-map-stem{width:2px;height:25px;background:#aab6e9;margin:0 auto}
.skill-map-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;position:relative}
.skill-map-grid:before{content:"";position:absolute;left:10%;right:10%;top:-1px;height:1px;background:#aab6e9}
.skill-map-card{position:relative;background:#fff;border:1px solid #e3e9f3;border-radius:15px;padding:15px;box-shadow:0 8px 22px #233b6409}
.skill-map-card:before{content:"";position:absolute;left:50%;top:-15px;width:1px;height:15px;background:#aab6e9}
.skill-map-category{font:750 13px Manrope,sans-serif;color:#26385d;margin:0 0 9px}
.skill-map-count{float:right;font:650 10px 'DM Sans',sans-serif;color:#8b97ae;background:#f2f5fb;border-radius:999px;padding:3px 7px}
.skill-node{display:inline-block;background:#f3f6ff;border:1px solid #e3e9fc;color:#465ca4;border-radius:9px;padding:5px 8px;margin:3px;font-size:11px;font-weight:650}
.chat-notice{background:#f3f6fc;border:1px solid #e3e9f3;border-radius:11px;padding:10px 13px;color:#71809a;font-size:12px;margin:5px 0 16px}

/* Responsive: keep spacing, type and card layout stable as the window narrows */
@media (max-width:1100px){
  .block-container{padding:1.6rem 1.5rem 2.4rem}
  .metrics-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
  [data-testid="stSidebar"]{width:268px!important}
}
@media (max-width:820px){
  .block-container{padding:1.3rem 1rem 2rem}
  .feature-grid,.step-grid,.trust-strip{grid-template-columns:1fr}
  .match-hero{padding:22px 20px;border-radius:16px}
  .soft-card{padding:17px}
  .title-block{gap:10px}
  [data-testid="stSidebar"]{width:240px!important}
}
@media (max-width:560px){
  .metrics-grid{grid-template-columns:1fr}
  .hero-title{font-size:27px}
  .hero-copy{font-size:14px}
  .status-pill{font-size:10px;padding:6px 9px}
  .match-hero h1{font-size:27px}
  .match-pane{min-height:0}
  .block-container{padding:1rem .75rem 1.6rem}
}
</style>
""", unsafe_allow_html=True)


REMOTE_MODE = bool(os.environ.get("MODEL_API_URL", "").strip())


@st.cache_resource(show_spinner="Connecting to your model…" if REMOTE_MODE else "Loading the local QLoRA model onto your GPU…")
def model_bundle():
    return load_finetuned()


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def model_error_message(exc):
    detail = str(exc).strip() or exc.__class__.__name__
    if REMOTE_MODE:
        return (
            "The laptop model service is unreachable. Restart `model_server.py` and the "
            "Cloudflare tunnel, then update the `MODEL_API_URL` secret if the tunnel URL changed. "
            f"Details: {detail}"
        )
    return f"Could not run the local model: {detail}"


def extract_uploaded_text(upload):
    suffix = Path(upload.name).suffix.lower()
    if suffix not in (".pdf", ".docx"):
        raise ValueError("Please upload a PDF or DOCX resume.")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="resume-dashboard-", suffix=suffix, delete=False) as handle:
            handle.write(upload.getvalue())
            temp_path = Path(handle.name)
        docs = load_document(temp_path)
        return "\n\n".join(doc.page_content for doc in docs).strip()
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)


def render_brand():
    if LOGO.exists():
        encoded = base64.b64encode(LOGO.read_bytes()).decode("ascii")
        st.markdown(f'''<div class="brand-logo"><img src="data:image/png;base64,{encoded}" alt="Resume Intelligence"></div>''', unsafe_allow_html=True)
    else:
        st.markdown('''<div class="brand"><div class="brand-mark">✦</div><div><div class="brand-name">Resume Intelligence</div><div class="brand-sub">Resume intelligence workspace</div></div></div>''', unsafe_allow_html=True)


training = read_json(TRAINING_RESULTS)
training_v2_hard = read_json(TRAINING_RESULTS_V2_HARD)
training_v3 = read_json(TRAINING_RESULTS_V3)
evaluation = read_json(EVAL_RESULTS)
task_evaluation = read_json(TASK_EVAL_RESULTS)
adapter_comparison = read_json(ADAPTER_COMPARISON)
active_adapter = read_json(ACTIVE_ADAPTER_FILE)
hard_results = read_json(HARD_RESULTS)
hard_results_v2_hard = read_json(HARD_RESULTS_V2_HARD)
v3_complete = V3_ADAPTER_DIR.exists() and bool(training_v3)


def active_adapter_result():
    """Return the comparison result matching the promoted adapter, if available."""
    results = adapter_comparison.get("results", {})
    configured = adapter_comparison.get("evaluation_config", {}).get("adapters", {})
    wanted = active_adapter.get("adapter_dir") or configured.get("current")
    for result in results.values():
        if result.get("adapter_dir") == wanted:
            return result
    return {}


active_result = active_adapter_result()
active_metrics = active_result.get("cleaned_reference", {}).get("metrics", {})
active_config = adapter_comparison.get("evaluation_config", {})
active_name = str(active_adapter.get("adapter_dir", "models/qlora_adapter_v2"))
if active_name.endswith("_v3"):
    active_training = training_v3
elif active_name.endswith("_hard"):
    active_training = training_v2_hard
else:
    active_training = training


def hard_summary(record):
    summary = record.get("summary", {})
    return {
        "passed": summary.get("passed", 0),
        "raw_passed": summary.get("raw_passed", 0),
        "total": summary.get("total", 0),
        "json_valid": summary.get("json_valid_rate", 0),
        "guarded_f1": summary.get("mean_f1", 0),
        "raw_f1": summary.get("raw_mean_f1", 0),
    }


v2_hard_summary = hard_summary(hard_results_v2_hard)
sidebar = st.sidebar
render_brand()
sidebar.markdown(
    '<div class="side-intro"><div class="side-intro-title">Your career workspace</div>'
    '<div class="side-intro-copy">Four focused tools, one private laptop model.</div></div>',
    unsafe_allow_html=True,
)
sidebar.markdown('<div class="side-nav-label">Navigate</div>', unsafe_allow_html=True)
page = sidebar.radio("Workspace", ["Overview", "Resume studio", "Job compatibility", "About the model"], label_visibility="collapsed", key="workspace_page")
sidebar.divider()
sidebar.markdown(
    f'''<div class="side-status">
        <div class="side-status-row"><span class="side-dot"></span><div>
        <div class="side-status-label">Workspace</div>
        <div class="side-status-value">Ready to use</div></div></div>
        <div class="side-status-foot">Files are parsed by the cloud page; text goes to your laptop over an encrypted tunnel<br>Results are checked against your resume</div>
    </div>''',
    unsafe_allow_html=True,
)


def title_block(kicker, title, copy, pill="LOCAL MODEL READY"):
    st.markdown(
        f'''<div class="title-block">
            <div class="title-copy"><div class="eyebrow">{html.escape(kicker)}</div>
            <div class="hero-title">{html.escape(title)}</div>
            <div class="hero-copy">{html.escape(copy)}</div></div>
            <div class="title-side"><span class="status-pill"><span class="status-dot"></span>{html.escape(pill)}</span></div>
        </div>''',
        unsafe_allow_html=True,
    )


def metric_card_html(label, value, note):
    return (
        f'<div class="metric-card"><div class="metric-label">{html.escape(str(label))}</div>'
        f'<div class="metric-value">{html.escape(str(value))}</div>'
        f'<div class="metric-note">{html.escape(str(note))}</div></div>'
    )


def metric_card(label, value, note):
    st.markdown(metric_card_html(label, value, note), unsafe_allow_html=True)


def resume_upload_panel():
    upload_col, status_col = st.columns([1.65, 1])
    with upload_col:
        st.markdown('<div class="eyebrow">ADD YOUR RESUME</div>', unsafe_allow_html=True)
        upload = st.file_uploader("Choose a PDF or DOCX", type=["pdf", "docx"], key="resume_upload", help="Maximum file size: 15 MB. The temporary file is removed after text extraction.")
    if upload is not None and st.session_state.get("upload_signature") != (upload.name, upload.size):
        try:
            st.session_state.resume_text = extract_uploaded_text(upload)
            st.session_state.upload_signature = (upload.name, upload.size)
            st.session_state.resume_name = upload.name
            st.session_state.pop("resume_error", None)
        except Exception as exc:
            st.session_state.resume_error = str(exc)
    with status_col:
        st.markdown('<div class="eyebrow">WORKSPACE STATUS</div>', unsafe_allow_html=True)
        if st.session_state.get("resume_error"):
            st.error(st.session_state.resume_error)
        elif st.session_state.get("resume_text"):
            name = st.session_state.get("resume_name", "Resume")
            words = len(st.session_state.resume_text.split())
            st.markdown(f'<div class="metric-card"><div class="metric-label">RESUME READY</div><div class="metric-value" style="font-size:18px">{html.escape(name)}</div><div class="metric-note">{words:,} words extracted</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="metric-card"><div class="metric-label">NO RESUME LOADED</div><div class="metric-value" style="font-size:18px">Ready when you are</div><div class="metric-note">PDF or DOCX · up to 15 MB</div></div>', unsafe_allow_html=True)
    return st.session_state.get("resume_text", "")


def open_resume_studio():
    st.session_state.workspace_page = "Resume studio"


PROFILE_LABELS = {
    "candidate_profile": "Candidate profile", "profile": "Candidate profile",
    "personal_info": "Candidate details", "personal_information": "Candidate details",
    "summary": "Profile summary", "professional_summary": "Profile summary",
    "education": "Education", "skills": "Skills", "experience": "Experience",
    "work_experience": "Experience", "projects": "Projects",
    "certifications": "Certifications", "certificates": "Certifications",
}


def humanize_key(value):
    return str(value).replace("_", " ").replace("-", " ").strip().title()


def render_profile_value(value):
    """Render model fields as readable cards and chips instead of a JSON tree."""
    if value is None or value == "" or value == [] or value == {}:
        st.caption("Not listed in the resume")
    elif isinstance(value, dict):
        for label, detail in value.items():
            st.markdown(f"<div class='profile-field-label'>{html.escape(humanize_key(label))}</div>", unsafe_allow_html=True)
            render_profile_value(detail)
    elif isinstance(value, list) and all(not isinstance(item, (dict, list)) for item in value):
        chips = "".join(f"<span class='profile-chip'>{html.escape(str(item))}</span>" for item in value if str(item).strip())
        st.markdown(chips or "<span class='profile-value'>Not listed in the resume</span>", unsafe_allow_html=True)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                title_key = next((key for key in ("title", "role", "position", "degree", "name", "project") if item.get(key)), None)
                meta_keys = [key for key in ("company", "organization", "institution", "location", "dates", "duration") if item.get(key)]
                with st.container(border=True):
                    if title_key:
                        st.markdown(f"<div class='profile-record-title'>{html.escape(str(item[title_key]))}</div>", unsafe_allow_html=True)
                    if meta_keys:
                        meta = " · ".join(str(item[key]) for key in meta_keys)
                        st.markdown(f"<div class='profile-record-meta'>{html.escape(meta)}</div>", unsafe_allow_html=True)
                    for key, detail in item.items():
                        if key != title_key and key not in meta_keys and detail not in (None, "", [], {}):
                            st.markdown(f"<div class='profile-field-label'>{html.escape(humanize_key(key))}</div>", unsafe_allow_html=True)
                            render_profile_value(detail)
            else:
                st.markdown(f"<div class='profile-value'>• &nbsp;{html.escape(str(item))}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='profile-value'>{html.escape(str(value))}</div>", unsafe_allow_html=True)


def render_profile(profile):
    if not isinstance(profile, dict):
        st.info("The response did not contain a structured profile.")
        render_profile_value(profile)
        return
    summary_key = next((key for key in ("summary", "professional_summary", "profile_summary", "objective") if isinstance(profile.get(key), str) and profile[key].strip()), None)
    if summary_key:
        st.markdown(f"<div class='profile-summary'>{html.escape(profile[summary_key])}</div>", unsafe_allow_html=True)
    sections = [(key, value) for key, value in profile.items() if key != summary_key and value not in (None, "", [], {})]
    if not sections:
        st.caption("No additional profile details were returned.")
        return
    for key, value in sections:
        title = PROFILE_LABELS.get(str(key).lower(), humanize_key(key))
        st.markdown(f"<div class='profile-section-title'>{html.escape(title)}</div>", unsafe_allow_html=True)
        render_profile_value(value)


SKILL_CATEGORIES = {
    "Programming languages": {"python", "java", "javascript", "typescript", "c++", "c#", "go", "golang", "rust", "ruby", "php", "swift", "kotlin", "scala", "r", "bash", "powershell"},
    "Frameworks & AI": {"pytorch", "tensorflow", "keras", "scikit-learn", "transformers", "langchain", "react", "node.js", "express", "django", "flask", "fastapi", "spring", ".net"},
    "Data & analytics": {"sql", "pandas", "numpy", "scipy", "xgboost", "lightgbm", "spark", "pyspark", "hadoop", "excel", "power bi", "tableau", "looker", "postgresql", "mysql", "sqlite", "oracle", "sql server", "mongodb", "redis", "cassandra", "dynamodb", "snowflake", "bigquery"},
    "Tools & platforms": {"aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible", "git", "github actions", "jenkins", "linux", "airflow", "mlflow"},
    "People & work skills": {"communication", "leadership", "teamwork", "collaboration", "problem solving", "critical thinking", "time management", "adaptability", "mentoring"},
}


def render_skill_map(skills):
    categories = []
    used = set()
    for name, vocabulary in SKILL_CATEGORIES.items():
        values = [skill for skill in skills if skill.casefold() in vocabulary]
        if values:
            categories.append((name, values))
            used.update(skill.casefold() for skill in values)
    other = [skill for skill in skills if skill.casefold() not in used]
    if other:
        categories.append(("Other detected skills", other))
    cards = "".join(
        f"<div class='skill-map-card'><div class='skill-map-category'>{html.escape(name)}<span class='skill-map-count'>{len(values)}</span></div>" + "".join(f"<span class='skill-node'>{html.escape(skill.title() if skill.islower() else skill)}</span>" for skill in values) + "</div>"
        for name, values in categories
    )
    st.markdown(f"<div class='skill-map'><div class='skill-map-hub'>SKILLS FOUND IN THIS RESUME · {len(skills)}</div><div class='skill-map-stem'></div><div class='skill-map-grid'>{cards}</div></div>", unsafe_allow_html=True)


def open_job_compatibility():
    st.session_state.workspace_page = "Job compatibility"


if page == "Overview":
    title_block(
        "WELCOME",
        "Your resume, made easy to read.",
        "Add a resume, see your skills clearly, and check how well you match a job. The page runs in the cloud; the model runs on your laptop.",
        pill="CLOUD UI · LAPTOP MODEL",
    )

    action_left, action_right = st.columns([1, 1])
    with action_left:
        st.button("Add a resume →", type="primary", on_click=open_resume_studio, key="home_add_resume")
    with action_right:
        st.button("Check a job →", on_click=open_job_compatibility, key="home_check_job")
    st.write("")

    st.markdown('<div class="eyebrow">HOW IT WORKS</div><div class="section-title">Three simple steps</div><div class="section-copy">No technical setup. Just upload, review and compare.</div>', unsafe_allow_html=True)
    steps = [
        ("1", "Add your resume", "Upload a PDF or DOCX file. Extracted text is sent only to your laptop model."),
        ("2", "See your profile", "View your skills, experience, education and projects in one place."),
        ("3", "Compare with a job", "Paste a job description and see what matches and what to learn next."),
    ]
    step_cards = "".join(
        f'<div class="step-card"><div class="step-number">{number}</div><div class="step-title">{html.escape(title)}</div><div class="step-copy">{html.escape(desc)}</div></div>'
        for number, title, desc in steps
    )
    st.markdown(f'<div class="step-grid">{step_cards}</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="soft-card"><div class="eyebrow">GOOD TO KNOW</div><div class="section-title">Helpful, not final</div><div class="section-copy">This tool gives you a clear starting point. Always check the results against your original resume.</div></div>', unsafe_allow_html=True)
    trust_items = [
        ("Private", "Your resume text goes to your own laptop, not to a third-party AI service."),
        ("Grounded", "Results are checked against what is actually written in your resume."),
        ("Clear", "Plain summaries, skill lists and practical next steps."),
    ]
    trust_html = "".join(
        f'<div class="trust-item"><b>{html.escape(label)}</b>{html.escape(desc)}</div>'
        for label, desc in trust_items
    )
    st.markdown(f'<div class="trust-strip">{trust_html}</div>', unsafe_allow_html=True)
    st.caption("Want the model details and test results? Open “About the model” in the sidebar.")

elif page == "Resume studio":
    title_block("RESUME STUDIO · PROFILE TOOLS", "Unpack your experience.", "Build a grounded profile, map your skills and ask questions about the details in your resume.", pill="CLOUD UI · LAPTOP MODEL" if REMOTE_MODE else "LOCAL MODEL READY")
    resume_text = resume_upload_panel()
    if not resume_text:
        st.info("Upload a PDF or DOCX resume above to get started.")
    else:
        st.caption(f"Loaded: **{st.session_state.get('resume_name', 'resume')}** · {len(resume_text.split()):,} words extracted")
        tab_profile, tab_skills, tab_qa = st.tabs(["✦  Profile analysis", "⌕  Skill map", "↗  Ask your resume"])
        with tab_profile:
            st.markdown('<div class="section-title">A grounded profile</div><div class="section-copy">The model uses only information present in the uploaded document.</div>', unsafe_allow_html=True)
            profile, failed_sections = {}, []
            if st.button("Analyze my resume", type="primary", key="profile"):
                with st.spinner("Analyzing each resume section…"):
                    progress = st.progress(0, text="Preparing focused extraction…")
                    try:
                        model, tokenizer = model_bundle()
                        profile, failed_sections = analyze_resume(
                            resume_text,
                            model,
                            tokenizer,
                            progress=lambda current, total, task: progress.progress(
                                current / total, text=f"Extracting {humanize_key(task).lower()}…"
                            ),
                            max_seconds=120,
                        )
                    except Exception as exc:
                        st.error(model_error_message(exc))
                    finally:
                        progress.empty()
                if profile:
                    render_profile(profile)
                else:
                    st.warning("The model did not return a valid structured profile. Review the resume text and try again.")
                if failed_sections:
                    st.warning("Some sections could not be parsed as JSON: " + ", ".join(humanize_key(x) for x in failed_sections) + ". Other sections are shown above; verify all results against the resume.")
        with tab_skills:
            skills = extract_skills(resume_text)
            st.markdown('<div class="section-title">Your skill map</div><div class="section-copy">Skills are grouped by area using a transparent vocabulary match. Verify context and proficiency yourself.</div>', unsafe_allow_html=True)
            if skills:
                render_skill_map(skills)
            else:
                st.info("No skills from the current project vocabulary were detected.")
        with tab_qa:
            st.markdown('<div class="section-title">Ask your resume</div><div class="section-copy">Retrieval finds relevant passages before the model answers.</div>', unsafe_allow_html=True)
            st.markdown('<div class="chat-notice">Chat history is not saved. Each answer is temporary and clears when you ask another question, refresh, or leave this workspace.</div>', unsafe_allow_html=True)
            question = st.text_input("Question", placeholder="Which projects mention Python?")
            if st.button("Find an answer", type="primary", key="question"):
                if not question.strip():
                    st.warning("Enter a question first.")
                else:
                    with st.spinner("Searching resume passages and generating an answer…"):
                        try:
                            if REMOTE_MODE:
                                from src.inference.remote_client import answer_resume_question
                                answer, passages = answer_resume_question(question, resume_text)
                            else:
                                from langchain_core.documents import Document
                                from langchain_community.vectorstores import FAISS
                                from src.rag.embeddings import get_embeddings
                                from src.rag.text_splitter import split_documents
                                docs = split_documents([Document(page_content=resume_text, metadata={"source": st.session_state.get("resume_name", "resume")})])
                                store = FAISS.from_documents(docs, get_embeddings())
                                passages = store.similarity_search(question, k=4)
                                context = "\n\n".join(item.page_content for item in passages)
                                model, tokenizer = model_bundle()
                                answer = generate(f"Answer only from this retrieved resume evidence. Quote the exact resume sentence(s) that support the answer. If the fact is absent, reply exactly 'Not found'.\nQUESTION: {question}\nRETRIEVED RESUME TEXT:\n{context}", model, tokenizer, max_new_tokens=256, max_seconds=90)
                            from src.rag.answer_guard import guard_answer
                            passage_texts = [getattr(item, "page_content", str(item)) for item in passages]
                            answer = guard_answer(answer, question, passage_texts)
                        except Exception as exc:
                            st.error(model_error_message(exc))
                            answer, passages = "", []
                    if answer:
                        st.markdown("**Answer**")
                        st.write(answer)
                    if passages:
                        with st.expander("Retrieved evidence"):
                            for i, passage in enumerate(passages, 1):
                                st.markdown(f"**Passage {i}**")
                                st.write(getattr(passage, "page_content", passage))

elif page == "Job compatibility":
    st.markdown('''<div class="match-hero"><div class="eyebrow">JOB COMPATIBILITY · ROLE MATCH LAB</div><h1>Make the overlap concrete.</h1><p>Compare skills in a job brief with evidence from your resume. Review matches and gaps before deciding what to highlight or learn.</p></div>''', unsafe_allow_html=True)
    resume_text = st.session_state.get("resume_text", "")
    if not resume_text:
        st.markdown('<div class="resume-chip">No resume linked yet · Add one in Resume Studio to enable comparison.</div>', unsafe_allow_html=True)
        st.button("Open Resume Studio →", type="primary", on_click=lambda: setattr(st.session_state, "workspace_page", "Resume studio"))
    else:
        resume_name = html.escape(st.session_state.get("resume_name", "Uploaded resume"))
        st.markdown(f'<div class="resume-chip">RESUME LINKED &nbsp;·&nbsp; {resume_name} &nbsp;·&nbsp; {len(resume_text.split()):,} words</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Role brief</div><div class="section-copy">Paste the job description below. The score uses Python skill overlap; the model does not invent a percentage.</div>', unsafe_allow_html=True)
    if "job_description_input" not in st.session_state:
        st.session_state.job_description_input = st.session_state.get("saved_job_description", "")
    description = st.text_area("Job description", height=230, placeholder="Paste the responsibilities, requirements and preferred skills…", key="job_description_input", on_change=lambda: setattr(st.session_state, "saved_job_description", st.session_state.get("job_description_input", "")))
    if "compatibility_result" not in st.session_state:
        st.session_state.compatibility_result = None
    if st.button("Run compatibility check", type="primary", disabled=not bool(resume_text)):
        if not description.strip():
            st.warning("Paste a job description to continue.")
        else:
            st.session_state.compatibility_result = match(resume_text, description)
            st.session_state.compatibility_description = description
            st.session_state.compatibility_resume = resume_text
            st.session_state.pop("compatibility_summary", None)
    result = st.session_state.get("compatibility_result")
    if (
        result
        and st.session_state.get("compatibility_description") == description
        and st.session_state.get("compatibility_resume") == resume_text
    ):
        st.markdown("### Compatibility snapshot")
        a, b, c = st.columns(3)
        a.metric("Skill overlap", f"{result['percentage']:.0f}%", help="Matched detected skills divided by detected job skills. This is a lexical estimate.")
        b.metric("Skills matched", len(result["matched"]))
        c.metric("Skills not found", len(result["missing"]))
        st.progress(result["percentage"] / 100, text="Detected skill overlap")
        left, right = st.columns(2)
        with left:
            st.markdown('<div class="match-pane"><div class="eyebrow">ALREADY IN YOUR RESUME</div><div class="section-title">Matched skills</div></div>', unsafe_allow_html=True)
            if result["matched"]:
                st.success(" · ".join(result["matched"]))
            else:
                st.info("No direct matches found in the current skill vocabulary.")
        with right:
            st.markdown('<div class="match-pane"><div class="eyebrow">POTENTIAL GAPS</div><div class="section-title">Skills not found</div></div>', unsafe_allow_html=True)
            if result["missing"]:
                st.warning(" · ".join(result["missing"]))
            elif result.get("denominator"):
                st.success("No missing skills from the detected set.")
            else:
                st.info("No skill terms detected in the role brief.")
        st.caption("A skill missing from the resume may still be one you have. This is a candidate-support tool, not a hiring recommendation.")
        improvement = build_improvement_suggestions(result)
        if improvement.get("triggered") and improvement.get("items"):
            st.markdown('<div class="match-pane improvement-pane"><div class="eyebrow">BELOW 90% · GROUNDED NEXT STEPS</div><div class="section-title">Improvement suggestions</div></div>', unsafe_allow_html=True)
            st.caption("Built only from detected gaps; no experience or qualifications are added.")
            for suggestion in improvement["items"]:
                st.markdown(f"- {html.escape(suggestion)}")
        elif improvement.get("notice"):
            st.info(improvement["notice"])
        with st.expander("Generate an evidence summary"):
            if st.button("Explain the comparison", key="explain"):
                with st.spinner("Generating a short evidence summary…"):
                    try:
                        model, tokenizer = model_bundle()
                        prompt = "Using only resume and job description evidence, summarize matched and missing skills and identify relevant experience or projects. Do not invent facts or calculate a score.\nRESUME:\n" + resume_text + "\nJOB DESCRIPTION:\n" + description
                        st.session_state.compatibility_summary = generate(prompt, model, tokenizer, max_new_tokens=256, max_seconds=90)
                    except Exception as exc:
                        st.error(model_error_message(exc))
            if st.session_state.get("compatibility_summary"):
                st.markdown(st.session_state["compatibility_summary"])

else:
    title_block("ABOUT THIS MODEL", "Built for learning. Grounded in evidence.", "A local QLoRA fine-tune served from your laptop. The page runs in the cloud and reaches it through an encrypted tunnel; no third-party model API is used.")
    st.markdown("### Model status")
    v2_summary = hard_summary(hard_results)
    v3_comparison = adapter_comparison.get("comparison", {})
    if not v3_complete:
        v3_role = "Candidate not available"
        v3_evidence = "No completed v3 adapter artifact found"
        v3_decision = "Comparison not available"
    elif not v3_comparison:
        v3_role = "Completed candidate"
        v3_evidence = f"Validation loss {training_v3.get('validation_metrics', {}).get('eval_loss', 0):.3f}"
        v3_decision = "Comparison artifact not found"
    else:
        v3_role = "Completed candidate"
        v3_evidence = "Held-out 50-sample comparison complete"
        v3_decision = (
            "Promotion recommended; not deployed (v2 still active)"
            if v3_comparison.get("promote")
            else "Evaluated; not promoted"
        )
    st.dataframe(
        [
            {"Model": "qlora_adapter_v2", "Role": "Active", "Evidence": "Raw hard suite 2/25 · guarded 25/25", "Decision": "Kept"},
            {"Model": "qlora_adapter_v2_hard", "Role": "Separate copy", "Evidence": "Raw hard suite 25/25 after training on those cases", "Decision": "Not promoted"},
            {"Model": "qlora_adapter_v3", "Role": v3_role, "Evidence": v3_evidence, "Decision": v3_decision},
        ],
        width="stretch",
        hide_index=True,
    )
    st.caption("The active app path always applies the evidence guard. The 25-case suite is held out for v2 but was used to train the v2-hard copy; it is a memorization check for that copy.")

    st.markdown("### Hard-case robustness")
    hard_rows = [
        {
            "System": "Active v2 · raw",
            "Exact pass": f"{v2_summary.get('raw_passed', 0)}/{v2_summary.get('total', 0)}",
            "JSON valid": f"{v2_summary.get('json_valid', 0) * 100:.0f}%",
            "Mean F1": f"{v2_summary.get('raw_f1', 0):.3f}",
        },
        {
            "System": "Active v2 · guarded",
            "Exact pass": f"{v2_summary.get('passed', 0)}/{v2_summary.get('total', 0)}",
            "JSON valid": "recovered",
            "Mean F1": f"{v2_summary.get('guarded_f1', 0):.3f}",
        },
        {
            "System": "v2-hard copy · raw",
            "Exact pass": f"{v2_hard_summary.get('raw_passed', 0)}/{v2_hard_summary.get('total', 0)}",
            "JSON valid": f"{v2_hard_summary.get('json_valid', 0) * 100:.0f}%",
            "Mean F1": f"{v2_hard_summary.get('raw_f1', 0):.3f}",
        },
    ]
    st.dataframe(hard_rows, width="stretch", hide_index=True)
    st.caption("See `evaluation_results/hard_test_report.md` and `evaluation_results/hard_test_v2_hard_report.md` for definitions and limitations. On a separate untouched 10-case sanity suite, raw v2 and raw v2-hard each pass 1/10; both guarded paths pass 10/10.")

    st.markdown("### Training run · active adapter")
    col1, col2, col3 = st.columns(3)
    col1.metric("Training examples", f"{active_training.get('training_examples', 0):,}")
    col2.metric("Training loss", f"{active_training.get('train_metrics', {}).get('train_loss', 0):.3f}")
    col3.metric("Validation loss", f"{active_training.get('validation_metrics', {}).get('eval_loss', 0):.3f}")
    st.markdown("### Held-out adapter comparison")
    if adapter_comparison:
        labels = {"current": "Current adapter (v2)", "candidate": "Candidate adapter (v3)"}
        rows = []
        for key in ("current", "candidate"):
            item = adapter_comparison.get("results", {}).get(key, {})
            cleaned = item.get("cleaned_reference", {})
            metrics = cleaned.get("metrics", {})
            rows.append({
                "Adapter": labels[key],
                "Samples": active_config.get("test_n", 0),
                "JSON validity": cleaned.get("json_validity", 0),
                "Precision": metrics.get("precision", 0),
                "Recall": metrics.get("recall", 0),
                "Field F1": metrics.get("f1", 0),
                "Exact response": metrics.get("exact_sample_match", 0),
                "Validation loss": item.get("common_validation_loss"),
            })
        st.dataframe(rows, width="stretch", hide_index=True, column_config={
            "JSON validity": st.column_config.ProgressColumn("JSON validity", min_value=0, max_value=1, format="%.0f%%"),
            "Precision": st.column_config.NumberColumn("Precision", format="%.3f"),
            "Recall": st.column_config.NumberColumn("Recall", format="%.3f"),
            "Field F1": st.column_config.NumberColumn("Field F1", format="%.3f"),
            "Exact response": st.column_config.ProgressColumn("Exact response", min_value=0, max_value=1, format="%.0f%%"),
            "Validation loss": st.column_config.NumberColumn("Validation loss", format="%.4f"),
        })
        counts = active_config.get("test_task_counts", {})
        st.caption("Task-balanced sample: " + ", ".join(f"{task} {count}" for task, count in sorted(counts.items())) + f" · seed {active_config.get('seed')} · {active_config.get('max_resume_tokens')}-token resume window · greedy generation · {active_config.get('max_new_tokens')}-token output cap.")
        decision = adapter_comparison.get("comparison", {})
        deltas = decision.get("deltas_candidate_minus_current", {})
        status = "recommended for promotion, but not deployed (v2 remains active)" if decision.get("promote") else "not promoted; current adapter kept"
        loss_delta = deltas.get("common_validation_loss")
        loss_delta_text = "not available" if loss_delta is None else f"{loss_delta:+.4f}"
        st.info(f"The v3 candidate was **{status}**. Nested-field F1 delta: {deltas.get('f1', 0)*100:+.1f} points; JSON-validity delta: {deltas.get('json_validity', 0)*100:+.1f} points; exact-response delta: {deltas.get('exact_sample_match', 0)*100:+.1f} points; common validation-loss delta: {loss_delta_text}. This is a small held-out diagnostic, not a population accuracy estimate.")
        st.caption("Metrics use the cleaned reference schema for both adapters; raw-reference metrics are retained in the JSON artifact. Sample size is too small to support general accuracy claims.")
    else:
        rows = []
        for key, label in [("base", "Base model"), ("qlora", "QLoRA"), ("qlora_rag", "QLoRA + RAG")]:
            item = evaluation.get(key, {})
            rows.append({"System": label, "Samples": item.get("n", 0), "JSON validity": item.get("json_validity", 0), "Field F1": None})
        if task_evaluation:
            rows.append({"System": "QLoRA · task-balanced recheck", "Samples": task_evaluation.get("n", 0), "JSON validity": task_evaluation.get("json_validity", 0), "Field F1": task_evaluation.get("metrics", {}).get("f1", 0)})
        if rows:
            st.dataframe(rows, width="stretch", hide_index=True, column_config={"JSON validity": st.column_config.ProgressColumn("JSON validity", min_value=0, max_value=1, format="%.0f%%"), "Field F1": st.column_config.NumberColumn("Field F1", format="%.3f")})
        if not v3_complete:
            st.info("No v2/v3 comparison artifact was found. v3 completed 3 epochs after resuming from checkpoint-612, but the held-out promotion comparison has not finished yet.")
        else:
            st.warning("No adapter comparison artifact was found. Run `python -m src.evaluation.adapter_comparison` before drawing conclusions.")
    st.caption("This is an educational candidate-support tool, not a hiring or rejection system. Always verify extracted details against the source resume.")
    st.markdown("### Methods")
    st.write("**QLoRA** adapts the pretrained model with low-rank weights while loading the frozen base in 4-bit NF4. **RAG** separately retrieves local resume passages at answer time; it does not train the model. Uploaded files and vector indexes are not retained by this dashboard.")

st.markdown("<div style='border-top:1px solid #e3e9f2;margin-top:38px;padding-top:15px;color:#95a0b3;font-size:11px'>RESUME INTELLIGENCE · LOCAL EDUCATIONAL TOOL · REVIEW ALL GENERATED CONTENT</div>", unsafe_allow_html=True)
