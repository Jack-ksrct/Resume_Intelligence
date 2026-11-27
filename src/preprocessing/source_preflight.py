"""Fetch compact source/card metadata without downloading dataset payloads."""
import json
from datetime import datetime, timezone
from pathlib import Path
from huggingface_hub import HfApi

REPOS={"resume_parser":"md-zain/resume-parser-dataset","job_matching":"nonameee12233/job-resume-matching","skill_extractor":"keerthanshetty/resume-skill-extractor-dataset","resume_ner":"Mehyaar/Annotated_NER_PDF_Resumes","opensporks":"opensporks/resumes"}
def main():
    api=HfApi(); report={"fetched_at_utc":datetime.now(timezone.utc).isoformat(),"datasets":{}}
    for key,repo in REPOS.items():
        try:
            info=api.dataset_info(repo,files_metadata=True); card=info.card_data or {}
            if hasattr(card,"to_dict"): card=card.to_dict()
            siblings=info.siblings or []
            report["datasets"][key]={"repo_id":repo,"source_url":f"https://huggingface.co/datasets/{repo}","revision":info.sha,"license":card.get("license"),"card_metadata":card,"repository_file_count":len(siblings),"total_file_bytes":sum(getattr(f,"size",0) or 0 for f in siblings),"sample_files":[x.rfilename for x in siblings[:12]],"status":"metadata_verified; payload download pending"}
        except Exception as exc: report["datasets"][key]={"repo_id":repo,"status":"metadata_fetch_failed","error":f"{type(exc).__name__}: {exc}"}
    out=Path("datasets/source_preflight.json"); out.write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    print(json.dumps({k:{"revision":v.get("revision"),"license":v.get("license"),"repository_file_count":v.get("repository_file_count"),"status":v.get("status")} for k,v in report["datasets"].items()},indent=2))
if __name__=="__main__": main()
