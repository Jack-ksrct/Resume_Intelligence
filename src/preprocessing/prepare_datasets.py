"""Convert verified structured annotations to training chat examples; report quality."""
import json, hashlib
from pathlib import Path
import csv
from collections import Counter
from .text_cleaner import clean_text, sanitize_target
from .label_cleaner import clean_target
from .dataset_builder import SYSTEM
from ..prompting.extraction_tasks import TASK_PROMPTS, build_task_prompt
from transformers import AutoTokenizer

ROOT=Path("datasets/raw")
FIELD_TASKS=TASK_PROMPTS

def pack_list(values, tokenizer, field, max_target_tokens=220):
    """Pack source annotation items into bounded JSON lists without dropping labels."""
    if not isinstance(values,list): return [values]
    if not values: return [[]]
    chunks=[]; current=[]
    for item in values:
        candidate=current+[item]
        serialized=json.dumps({field:candidate},ensure_ascii=True)
        if current and len(serialized)>max_target_tokens*4:
            chunks.append(current); current=[item]
        else: current=candidate
    if current: chunks.append(current)
    return chunks
def load_rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            try: yield json.loads(line)
            except Exception: continue
def process_resume_parser():
    target=Path("datasets/processed/resume_extraction"); target.mkdir(parents=True,exist_ok=True)
    counts={}; seen=set(); seen_text={s:set() for s in ("train","validation","test")}; quality={"missing_text":0,"missing_target":0,"malformed_target":0,"duplicates":0,"cross_split_leak_drops":0,"examples_by_task":{}}
    # Bound packed JSON targets cheaply; per-item HF tokenizer calls dominate preprocessing time.
    tokenizer=None
    src=ROOT/"resume_parser"
    source_files=list(src.glob("*.jsonl"))+list((src/"curated").glob("*.jsonl"))
    split_priority={"train":0,"validation":1,"test":2}; best_split={}
    for source_file in source_files:
        source_split=source_file.stem if source_file.stem in split_priority else "train"
        for source_row in load_rows(source_file):
            source_text=next((source_row.get(k) for k in ("resume","resume_text","text","Resume","Resume_str","content") if isinstance(source_row.get(k),str) and source_row[k].strip()),"")
            if source_text:
                source_hash=hashlib.sha256(clean_text(source_text).casefold().encode("utf-8")).hexdigest()
                if source_hash not in best_split or split_priority[source_split]>split_priority[best_split[source_hash]]: best_split[source_hash]=source_split
    for p in source_files:
        split=p.stem if p.stem in ("train","validation","test") else "train"
        output=[]
        for row in load_rows(p):
            text=next((row[k] for k in ("resume","resume_text","text","Resume","Resume_str","content") if isinstance(row.get(k),str) and row[k].strip()),"")
            if not text: quality["missing_text"]+=1; continue
            source_hash=hashlib.sha256(clean_text(text).casefold().encode("utf-8")).hexdigest()
            if split_priority[split]<split_priority[best_split.get(source_hash,split)]: quality["cross_split_leak_drops"]+=1; continue
            if source_hash in seen_text[split]: quality["duplicates"]+=1; continue
            seen_text[split].add(source_hash)
            target_value=next((row[k] for k in ("target_json","annotation","annotations","label","labels","parsed","structured","entities") if row.get(k) is not None),None)
            if target_value is None: quality["missing_target"]+=1; continue
            if isinstance(target_value,str):
                try: target_value=json.loads(target_value)
                except Exception: quality["malformed_target"]+=1; continue
            if not isinstance(target_value,(dict,list)): quality["malformed_target"]+=1; continue
            generated_by_task={}
            for field, task_prompt in FIELD_TASKS.items():
                if field not in target_value: continue
                cleaned_target,_=clean_target(field,{field:target_value[field]})
                for chunk in pack_list(cleaned_target[field],tokenizer,field):
                    safe_target=json.dumps(sanitize_target({field:chunk}),ensure_ascii=False)
                    try: json.loads(safe_target)
                    except Exception: quality["malformed_target"]+=1; continue
                    # Prompts already end with the JSON-only instruction; keep training and
                    # inference on the same shared task definitions.
                    prompt=build_task_prompt(field,clean_text(text),tokenizer=None)
                    ex={"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":prompt},{"role":"assistant","content":safe_target}]}
                    generated_by_task.setdefault(field,[]).append(ex)
            # Bound training to roughly one labeled task per source resume. Pick the task with a
            # stable hash; retain every packed answer chunk for that task so no chosen labels are lost.
            if generated_by_task:
                identity=str(row.get("resume_id") or row.get("id") or hashlib.sha256(clean_text(text).encode()).hexdigest())
                fields=sorted(generated_by_task)
                task_index=int(hashlib.sha256(identity.encode()).hexdigest()[:8],16)%len(fields)
                selected=fields[task_index]
                for ex in generated_by_task[selected]:
                    ex["task"]=selected
                    ex["category"]=row.get("category")
                    key=hashlib.sha256(json.dumps(ex,sort_keys=True,ensure_ascii=True).encode()).hexdigest()
                    if key in seen: quality["duplicates"]+=1; continue
                    seen.add(key); output.append(ex)
                    quality["examples_by_task"][selected]=quality["examples_by_task"].get(selected,0)+1
        (target/f"{split}.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in output),encoding="utf-8"); counts[split]=len(output)
    (target/"quality.json").write_text(json.dumps({"counts":counts,"quality":quality},indent=2),encoding="utf-8")
    return counts

def _stable_split(identity):
    n=int(hashlib.sha256(str(identity).encode()).hexdigest()[:8],16)%100
    return "test" if n<10 else ("validation" if n<20 else "train")

def process_supplementary():
    """Build only examples with explicit labels; keep sources isolated and ID-split."""
    summary={}
    for source, outname in (("skill_extractor","skill_extraction"),("resume_ner","resume_ner")):
        base=ROOT/source; outdir=Path("datasets/processed")/outname; outdir.mkdir(parents=True,exist_ok=True)
        splits={k:[] for k in ("train","validation","test")}; quality={"accepted":0,"missing_text":0,"missing_label":0,"invalid_offsets":0,"duplicates":0}; seen=set()
        for p in base.glob("*.jsonl"):
            if p.stem in splits and source!="skill_extractor": default_split=p.stem
            else: default_split=None
            for i,row in enumerate(load_rows(p)):
                if source=="skill_extractor":
                    text=row.get("job_description") if isinstance(row.get("job_description"),str) else None
                    skills=row.get("required_skills")
                    if isinstance(text,str) and text.strip() and skills is not None:
                        annotation={"title":row.get("title"),"required_skills":skills}
                    else: annotation=None
                else:
                    text=next((row.get(k) for k in ("resume","resume_text","text","cv","content","Resume","Resume_str") if isinstance(row.get(k),str) and row[k].strip()),None)
                    annotation=next((row.get(k) for k in ("skills","skill","entities","annotations","annotation","labels","label","output","answer") if row.get(k) is not None),None)
                if not text: quality["missing_text"]+=1; continue
                if annotation is None: quality["missing_label"]+=1; continue
                if isinstance(annotation,str):
                    try: parsed=json.loads(annotation)
                    except Exception: parsed=annotation
                    annotation=parsed
                # Validate span offsets where present. Convert a list of valid spans to text labels.
                if isinstance(annotation,list) and annotation and isinstance(annotation[0],dict):
                    extracted=[]; invalid=False
                    for span in annotation:
                        start=span.get("start",span.get("start_offset")); end=span.get("end",span.get("end_offset"))
                        label=span.get("label",span.get("entity",span.get("tag","entity")))
                        if start is None or end is None: continue
                        try: start=int(start); end=int(end)
                        except (TypeError,ValueError): invalid=True; break
                        if start<0 or end<=start or end>len(text): invalid=True; break
                        observed=text[start:end]
                        supplied=span.get("text")
                        if supplied and str(supplied)!=observed: invalid=True; break
                        extracted.append({"text":observed,"label":label})
                    if invalid: quality["invalid_offsets"]+=1; continue
                    if extracted: annotation=extracted
                elif isinstance(annotation,list) and annotation and isinstance(annotation[0],(list,tuple)):
                    extracted=[]; invalid=False
                    for span in annotation:
                        if len(span)<3: invalid=True; break
                        try: start,end=int(span[0]),int(span[1])
                        except (TypeError,ValueError): invalid=True; break
                        if start<0 or end<=start or end>len(text): invalid=True; break
                        observed=text[start:end]
                        if len(span)>3 and str(span[3]) and str(span[3])!=observed: invalid=True; break
                        extracted.append({"text":observed,"label":span[2]})
                    if invalid: quality["invalid_offsets"]+=1; continue
                    if extracted: annotation=extracted
                try: target=json.dumps(sanitize_target(annotation),ensure_ascii=False); json.loads(target)
                except Exception: quality["missing_label"]+=1; continue
                if source=="skill_extractor": prompt="Analyze the job description. Return its title and explicitly labeled required skills as JSON.\nJOB DESCRIPTION:\n"+clean_text(text)
                else: prompt=("Extract explicitly labeled skills from this resume. Return JSON using the source labels.\n" if source=="resume_ner" else "Extract the explicitly labeled resume skills. Return JSON only.\n")+"RESUME:\n"+clean_text(text)
                ex={"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":prompt},{"role":"assistant","content":target}]}
                key=hashlib.sha256(json.dumps(ex,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                if key in seen: quality["duplicates"]+=1; continue
                seen.add(key); identity=row.get("candidate_id",row.get("resume_id",row.get("id",f"{p.name}:{i}")))
                split=default_split or _stable_split(identity); splits[split].append(ex); quality["accepted"]+=1
        for split,rows in splits.items(): (outdir/f"{split}.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows),encoding="utf-8")
        (outdir/"quality.json").write_text(json.dumps({"counts":{k:len(v) for k,v in splits.items()},"quality":quality},indent=2),encoding="utf-8")
        summary[outname]={"counts":{k:len(v) for k,v in splits.items()},"quality":quality}
        if source=="skill_extractor": summary[outname]["attribution_note"]="Required-skill/title labels are reported by the dataset card as generated with Gemini 2.5 Flash Lite; original job-description sources are credited in datasets/raw/skill_extractor/source_metadata.json. No generation was performed by this project."
    # Inspect matching CSVs independently; no positional join is performed.
    match_dir=ROOT/"job_matching"; tables={}
    for name in ("cv.csv","job.csv","matches.csv"):
        files=list(match_dir.rglob(name)); tables[name]={"found":bool(files)}
        if files:
            try:
                with files[0].open(encoding="utf-8-sig",newline="") as f:
                    reader=csv.DictReader(f); rows=list(reader)
                tables[name].update({"columns":reader.fieldnames or [],"rows":len(rows),"missing_by_column":{key:sum(1 for r in rows if not (r.get(key) or "").strip()) for key in (reader.fieldnames or [])}})
                id_keys=("candidate_id","cv_id","resume_id","candidate","job_id","id") if name=="matches.csv" else (("job_id","id") if name=="job.csv" else ("candidate_id","cv_id","resume_id","id"))
                assignments={}; split_rows=[]
                for row in rows:
                    identity=next((row.get(k) for k in id_keys if row.get(k)),None)
                    if identity is None: identity=hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                    split=_stable_split(identity); assignments[str(identity)]=split
                    split_rows.append({**row,"_split":split})
                processed=Path("datasets/processed/job_matching")/name
                with processed.open("w",encoding="utf-8-sig",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=(reader.fieldnames or [])+["_split"]); writer.writeheader(); writer.writerows(split_rows)
                tables[name]["split_counts"]={k:sum(1 for r in split_rows if r["_split"]==k) for k in ("train","validation","test")}
                tables[name]["split_identity_fields"]=list(id_keys)
            except Exception as exc: tables[name]["error"]=str(exc)
    summary["job_matching_csv_inspection"]=tables
    Path("datasets/processed/job_matching").mkdir(parents=True,exist_ok=True)
    Path("datasets/processed/job_matching/schema_report.json").write_text(json.dumps(tables,indent=2),encoding="utf-8")
    # OpenSporks labels are analyzed as source categories only, never as structured parsing targets.
    opensporks={"rows":0,"missing_text":0,"duplicates":0,"categories":{},"top_words":[]}; category_counts=Counter(); words=Counter(); seen_text=set()
    for p in (ROOT/"opensporks").glob("*.jsonl"):
        for row in load_rows(p):
            opensporks["rows"]+=1
            text=next((row.get(k) for k in ("resume","resume_text","text","content","Resume","Resume_str") if isinstance(row.get(k),str) and row[k].strip()),None)
            if not text: opensporks["missing_text"]+=1; continue
            normalized=clean_text(text,anonymize_contacts=True)
            digest=hashlib.sha256(normalized.encode()).hexdigest()
            if digest in seen_text: opensporks["duplicates"]+=1
            seen_text.add(digest)
            words.update(w.lower() for w in normalized.split() if len(w)>1)
            category=row.get("category",row.get("Category",row.get("label")))
            if category is not None: category_counts[str(category)]+=1
    opensporks["categories"]=dict(category_counts.most_common())
    opensporks["top_words"]=words.most_common(50)
    opensporks["category_label_use"]="supplementary category analysis only; not ground-truth structured annotations"
    Path("datasets/processed/combined").mkdir(parents=True,exist_ok=True)
    Path("datasets/processed/combined/opensporks_analysis.json").write_text(json.dumps(opensporks,indent=2,ensure_ascii=False),encoding="utf-8")
    summary["opensporks_analysis"]=opensporks
    return summary

def main():
    counts=process_resume_parser()
    supplemental=process_supplementary()
    # Preserve parser splits exactly. Other sources remain available in raw/processed for audited extensions;
    # they are not mixed into supervised training until task labels and split IDs are validated.
    final=Path("datasets/final"); final.mkdir(parents=True,exist_ok=True)
    for split in ("train","validation","test"):
        src=Path("datasets/processed/resume_extraction")/f"{split}.jsonl"; dest=final/f"{split}.jsonl"
        dest.write_text(src.read_text(encoding="utf-8") if src.exists() else "",encoding="utf-8")
    report={"final_counts":counts,"supplementary_processing":supplemental,"test_used_for_training":False,"transformations":["unicode normalization","whitespace normalization","contact redaction","duplicate exact-message removal","JSON target validation","NER offset and label validation","upstream split preservation","separate stable ID split for supplementary examples","CSV files inspected separately without positional joins"]}
    Path("datasets/processed/preprocessing_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
