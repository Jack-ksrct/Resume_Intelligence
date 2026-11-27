"""Download the five requested HF datasets and record source metadata/counts."""
import json, hashlib, traceback
import csv
import zipfile
from pathlib import Path
from datetime import datetime, timezone
import os
os.environ.setdefault("HF_HOME",str(Path("datasets/cache/hf_home").resolve()))
os.environ.setdefault("HF_DATASETS_CACHE",str(Path("datasets/cache/datasets").resolve()))
from huggingface_hub import snapshot_download, HfApi
from datasets import load_dataset

ROOT=Path("datasets/raw")
SOURCES={
 "resume_parser":"md-zain/resume-parser-dataset",
 "job_matching":"nonameee12233/job-resume-matching",
 "skill_extractor":"keerthanshetty/resume-skill-extractor-dataset",
 "resume_ner":"Mehyaar/Annotated_NER_PDF_Resumes",
 "opensporks":"opensporks/resumes",
}

def save_splits(name, repo):
    target=ROOT/name; target.mkdir(parents=True,exist_ok=True)
    api=HfApi(); info=api.dataset_info(repo,files_metadata=True)
    card=api.dataset_info(repo, files_metadata=False).card_data or {}
    meta={"repo_id":repo,"source_url":f"https://huggingface.co/datasets/{repo}","revision":info.sha,"downloaded_at_utc":datetime.now(timezone.utc).isoformat(),"license":card.get("license"),"card_data":card,"files":[]}
    if name=="job_matching":
        # Download source CSVs as separate files; never infer joins from row position.
        files=api.list_repo_files(repo,repo_type="dataset")
        for filename in ("cv.csv","job.csv","matches.csv"):
            matches=[f for f in files if f.endswith(filename)]
            if not matches: meta.setdefault("warnings",[]).append(f"{filename} missing from repository"); continue
            path=snapshot_download(repo,repo_type="dataset",revision=info.sha,allow_patterns=matches,local_dir=str(target))
            meta["files"].extend(matches)
        table_counts={}
        for filename in ("cv.csv","job.csv","matches.csv"):
            found=list(target.rglob(filename))
            if not found: continue
            with found[0].open(encoding="utf-8-sig",newline="") as f:
                reader=csv.DictReader(f); table_counts[filename]={"records":sum(1 for _ in reader),"columns":reader.fieldnames or []}
        meta["counts"]=table_counts
    else:
        # Download the required machine-readable source files. Avoid duplicating every PDF where a
        # curated text table is provided, and preserve the selected raw source files locally.
        if name=="resume_parser": patterns=["README.md","curated/train.jsonl","curated/validation.jsonl","curated/test.jsonl"]
        elif name=="resume_ner": patterns=["README.md","ResumesJsonAnnotated.zip"]
        elif name=="opensporks": patterns=["README.md","Resume/Resume.csv"]
        else: patterns=None
        meta["files"]=patterns if patterns is not None else api.list_repo_files(repo,repo_type="dataset")
        snapshot_download(repo,repo_type="dataset",revision=info.sha,local_dir=str(target),allow_patterns=patterns)
        counts={}; errors=[]
        if name=="resume_ner":
            archives=list(target.glob("ResumesJsonAnnotated.zip"))
            if archives:
                out=target/"annotated"; out.mkdir(exist_ok=True)
                json_rows=[]
                with zipfile.ZipFile(archives[0]) as zf:
                    for member in zf.namelist():
                        if member.lower().endswith(".json") and not member.endswith("/"):
                            try: json_rows.append(json.loads(zf.read(member).decode("utf-8-sig")))
                            except Exception: errors.append(f"Malformed annotation JSON in {member}")
                (target/"annotated.jsonl").write_text("".join(json.dumps(row,ensure_ascii=True)+"\n" for row in json_rows),encoding="utf-8")
                counts["annotated_json_records"]=len(json_rows)
        try:
            if name=="resume_parser":
                # Source JSONL has heterogeneous nested target schemas. Count lines directly;
                # final assistant targets are serialized as uniform chat strings.
                counts={s:sum(1 for line in (target/"curated"/f"{s}.jsonl").open(encoding="utf-8") if line.strip()) for s in ("train","validation","test")}
                data={}
            elif name=="skill_extractor": data=load_dataset("parquet",data_files={"train":[str(p) for p in target.rglob("*.parquet")]})
            elif name=="opensporks": data=load_dataset("csv",data_files={"train":str(target/"Resume"/"Resume.csv")})
            elif name=="resume_ner": data={}
            else: data=load_dataset(str(target))
            for split,ds in data.items():
                counts[split]=len(ds)
                # JSONL convenience copy, preserving split name and all source columns.
                out=target/f"{split}.jsonl"
                with out.open("w",encoding="utf-8") as f:
                    for row in ds: f.write(json.dumps(row,ensure_ascii=True,default=str)+"\n")
        except Exception as e: errors.append(f"local dataset parsing failed: {type(e).__name__}: {e}")
        meta["counts"]=counts
        if errors: meta["warnings"]=errors
    meta["download_status"]="success" if (target.exists() and any(p.is_file() for p in target.rglob('*'))) else "partial"
    (target/"source_metadata.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    return meta

def main():
    report={"started_at_utc":datetime.now(timezone.utc).isoformat(),"datasets":{}}
    for name,repo in SOURCES.items():
        try: report["datasets"][name]=save_splits(name,repo)
        except Exception as e:
            report["datasets"][name]={"repo_id":repo,"source_url":f"https://huggingface.co/datasets/{repo}","download_status":"failed","error":f"{type(e).__name__}: {e}"}
            (ROOT/name).mkdir(parents=True,exist_ok=True)
            (ROOT/name/"download_error.txt").write_text(traceback.format_exc(),encoding="utf-8")
            print(f"FAILED {repo}: {type(e).__name__}: {e}")
        else: print(name, report["datasets"][name].get("download_status"),report["datasets"][name].get("counts"))
    report["finished_at_utc"]=datetime.now(timezone.utc).isoformat()
    Path("datasets/download_report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
if __name__=="__main__": main()
