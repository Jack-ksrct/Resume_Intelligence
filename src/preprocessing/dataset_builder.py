"""Normalize downloaded source records into chat-template SFT examples."""
import hashlib, json, re
from pathlib import Path
from .text_cleaner import clean_text

SYSTEM = "You are a resume intelligence assistant. Extract only information supported by the provided text. Never invent missing information. Return valid JSON only."
FIELDS = ("resume", "resume_text", "text", "cv", "content", "Resume", "Resume_str")
ANNOTATIONS = ("annotations", "annotation", "label", "labels", "structured", "parsed", "entities")

def _first(row, keys):
    for key in keys:
        val = row.get(key)
        if isinstance(val, str) and val.strip(): return val
    return ""

def _target(row):
    for key in ANNOTATIONS:
        value = row.get(key)
        if value is None: continue
        if isinstance(value, str):
            try: value = json.loads(value)
            except Exception: continue
        if isinstance(value, (dict, list)) and value: return value
    return None

def example_for_resume(row, task="resume"):
    text = clean_text(_first(row, FIELDS))
    target = _target(row)
    if not text or target is None: return None
    prompt = "Extract the education, skills, experience, projects and certifications from this resume."
    response = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    try: json.loads(response)
    except Exception: return None
    return {"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":prompt+"\n\nRESUME:\n"+text},{"role":"assistant","content":response}]}

def stable_split(identity):
    bucket = int(hashlib.sha256(str(identity).encode()).hexdigest()[:8], 16) % 100
    return "test" if bucket < 10 else ("validation" if bucket < 20 else "train")

def build_final(source_root="datasets/raw", output_root="datasets/final"):
    """Consume normalized JSON/JSONL records if downloader exported them."""
    out = {k:[] for k in ("train","validation","test")}; seen=set()
    for path in Path(source_root).rglob("*.jsonl"):
        if "test" in path.parts: split="test"
        elif "validation" in path.parts or "dev" in path.parts: split="validation"
        else: split="train"
        for line in path.read_text(encoding="utf-8").splitlines():
            try: row=json.loads(line)
            except Exception: continue
            ex=row if isinstance(row,dict) and "messages" in row else example_for_resume(row)
            if not ex: continue
            sig=hashlib.sha256(json.dumps(ex,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            if sig in seen: continue
            seen.add(sig); out[split].append(ex)
    # Do not move examples from source test sets; ensure non-empty eval is surfaced, never fabricated.
    for split, rows in out.items():
        path=Path(output_root)/f"{split}.jsonl"; path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    return {k:len(v) for k,v in out.items()}
