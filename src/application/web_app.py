"""Small loopback-only browser UI for the local resume QLoRA model.

Uses Python's standard library HTTP server; the model and uploaded documents stay local.
"""
import base64
import binascii
import json
import logging
import mimetypes
import secrets
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .main import read_resume
from ..matching.skill_matcher import extract_skills
from ..inference.finetuned_inference import load_finetuned, generate
from ..inference.profile_analysis import analyze_resume
from ..rag.answer_guard import guard_answer

HOST = "127.0.0.1"
PORT = 8765
MAX_UPLOAD = 15 * 1024 * 1024
# Only the loopback page is accepted; a DNS-rebinding Host must never reach the API.
ALLOWED_HOSTS = frozenset({"127.0.0.1:8765", "localhost:8765", "127.0.0.1", "localhost"})
ALLOWED_ORIGINS = frozenset({"http://127.0.0.1:8765", "http://localhost:8765"})
CSRF_HEADER = "X-CSRF-Token"
CSRF_TOKEN = secrets.token_hex(32)
_REQUEST_SLOTS = threading.BoundedSemaphore(1)
_REQUEST_WAIT_SECONDS = 5
_GENERATION_TIMEOUT_SECONDS = 90
_ASK_TIMEOUT_SECONDS = 120
_logger = logging.getLogger(__name__)
_model = None
_tokenizer = None

PAGE_TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Resume Intelligence LLM</title><meta name="csrf-token" content="__CSRF_TOKEN__">
<style>
:root{color-scheme:light;--ink:#182230;--muted:#667085;--line:#d9e0e8;--blue:#2859c5;--bg:#f4f7fb}*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,sans-serif}.shell{max-width:900px;margin:48px auto;padding:0 20px}.card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:28px;box-shadow:0 8px 28px #19375b0c}h1{margin:0 0 6px;font-size:28px}p{color:var(--muted);margin:0 0 22px}.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}input[type=file]{flex:1;min-width:240px;padding:12px;border:1px dashed #aab7c8;border-radius:10px;background:#fafcff}button{border:0;border-radius:10px;background:var(--blue);color:white;font-weight:650;padding:12px 18px;cursor:pointer}button:disabled{opacity:.55;cursor:wait}.tabs{display:flex;gap:8px;margin:22px 0 16px}.tab{background:#edf2fa;color:#334155}.tab.active{background:#182f68;color:#fff}#status{min-height:24px;margin:14px 0;color:#475467}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#101828;color:#e5edf8;padding:18px;border-radius:12px;min-height:170px;max-height:55vh;overflow:auto;margin:0}small{display:block;color:var(--muted);margin-top:14px}
</style></head><body><main class="shell"><section class="card"><h1>Resume Intelligence LLM</h1><p>Local resume analysis with your QLoRA fine-tuned Qwen model. Files are processed on this computer.</p>
<div class="row"><input id="file" type="file" accept=".pdf,.docx"><button id="run">Analyze resume</button></div>
<div class="tabs"><button class="tab active" data-mode="analyze">Profile analysis</button><button class="tab" data-mode="skills">Extract skills</button><button class="tab" data-mode="ask">Ask a question</button></div>
<div class="row" id="askrow" hidden><input id="question" type="text" placeholder="Ask something found in this resume" style="flex:1;padding:12px;border:1px solid var(--line);border-radius:10px"><button id="ask">Ask</button></div>
<div id="status" role="status">Choose a PDF or DOCX resume to begin.</div><pre id="result">Results will appear here.</pre><small>Educational candidate-support tool only. It does not make hiring decisions.</small></section></main>
<script>
let mode='analyze';const file=document.querySelector('#file'),status=document.querySelector('#status'),result=document.querySelector('#result'),run=document.querySelector('#run'),askrow=document.querySelector('#askrow');
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('active',x===b));mode=b.dataset.mode;askrow.hidden=mode!=='ask';run.hidden=mode==='ask';status.textContent=mode==='ask'?'Choose a resume and ask a question.':'Choose a PDF or DOCX resume to begin.'});
async function submit(action,question=''){if(!file.files[0]){status.textContent='Select a PDF or DOCX resume first.';return}const f=file.files[0];if(f.size>15*1024*1024){status.textContent='File is over the 15 MB limit.';return}run.disabled=true;document.querySelector('#ask').disabled=true;status.textContent='Loading the local model and analyzing… this can take a few minutes.';result.textContent='';try{const bytes=new Uint8Array(await f.arrayBuffer());let binary='';for(let i=0;i<bytes.length;i+=0x8000)binary+=String.fromCharCode(...bytes.subarray(i,i+0x8000));const r=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json','X-CSRF-Token':document.querySelector('meta[name="csrf-token"]').content},body:JSON.stringify({name:f.name,data:btoa(binary),action,question})});const body=await r.json();if(!r.ok)throw Error(body.error||'Request failed');result.textContent=typeof body.result==='string'?body.result:JSON.stringify(body.result,null,2);status.textContent='Done.'}catch(e){status.textContent='Could not complete analysis.';result.textContent=String(e)}finally{run.disabled=false;document.querySelector('#ask').disabled=false}}
run.onclick=()=>submit(mode);document.querySelector('#ask').onclick=()=>submit('ask',document.querySelector('#question').value);
</script></body></html>'''
PAGE = PAGE_TEMPLATE.replace("__CSRF_TOKEN__", CSRF_TOKEN)


def get_model():
    global _model, _tokenizer
    if _model is None:
        _model, _tokenizer = load_finetuned()
    return _model, _tokenizer


class Handler(BaseHTTPRequestHandler):
    def _reject_bad_context(self):
        host = (self.headers.get("Host") or "").strip().lower()
        origin = self.headers.get("Origin")
        if host not in ALLOWED_HOSTS or (origin is not None and origin.strip().lower() not in ALLOWED_ORIGINS):
            self.reply(403, {"error": "Forbidden."})
            return True
        return False

    def do_GET(self):
        if self._reject_bad_context():
            return
        if urlparse(self.path).path != "/":
            return self.send_error(404)
        page = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self):
        if self._reject_bad_context():
            return
        if urlparse(self.path).path != "/api/analyze":
            return self.send_error(404)
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            return self.reply(415, {"error": "Content-Type must be application/json."})
        provided_token = self.headers.get(CSRF_HEADER, "").encode("latin-1", "replace")
        if not secrets.compare_digest(provided_token, CSRF_TOKEN.encode("ascii")):
            return self.reply(403, {"error": "CSRF token missing or invalid."})
        if not _REQUEST_SLOTS.acquire(timeout=_REQUEST_WAIT_SECONDS):
            return self.reply(429, {"error": "Server busy; try again shortly."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_UPLOAD * 2:
                return self.reply(413, {"error": "Upload is empty or exceeds the 15 MB limit."})
            payload = json.loads(self.rfile.read(length))
            name = Path(payload.get("name", "resume")).name
            suffix = Path(name).suffix.lower()
            if suffix not in (".pdf", ".docx"):
                return self.reply(400, {"error": "Upload a PDF or DOCX file."})
            try:
                data = base64.b64decode(payload.get("data", ""), validate=True)
            except (binascii.Error, TypeError, ValueError):
                return self.reply(400, {"error": "Upload data is not valid base64."})
            if not data or len(data) > MAX_UPLOAD:
                return self.reply(413, {"error": "Upload is empty or exceeds the 15 MB limit."})
            action = payload.get("action", "analyze")
            if action not in ("analyze", "skills", "ask"):
                return self.reply(400, {"error": "Unsupported action."})
            with tempfile.NamedTemporaryFile(prefix="resume-llm-", suffix=suffix, delete=False) as tmp:
                tmp.write(data)
                tmp_path = Path(tmp.name)
            try:
                text = read_resume(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)
            if action == "skills":
                answer = {"skills": extract_skills(text)}
            else:
                model, tokenizer = get_model()
                if action == "ask":
                    question = str(payload.get("question", "")).strip()
                    if not question:
                        return self.reply(400, {"error": "Enter a question about the resume."})
                    prompt = "Answer only from the resume text. If absent, say not found and cite brief evidence.\nQUESTION: " + question + "\nRESUME:\n" + text
                    answer = generate(
                        prompt,
                        model,
                        tokenizer,
                        max_new_tokens=512,
                        max_seconds=_ASK_TIMEOUT_SECONDS,
                    )
                    answer = guard_answer(answer, question, [text])
                else:
                    profile, parse_errors = analyze_resume(
                        text,
                        model,
                        tokenizer,
                        max_new_tokens=512,
                        max_seconds=_GENERATION_TIMEOUT_SECONDS,
                    )
                    answer = profile
                    if parse_errors:
                        answer["parse_errors"] = parse_errors
            self.reply(200, {"result": answer})
        except Exception:
            _logger.exception("Unhandled error in POST /api/analyze from %s", self.client_address[0])
            self.reply(500, {"error": "Internal server error."})
        finally:
            _REQUEST_SLOTS.release()

    def reply(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Resume Intelligence LLM browser app: http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
