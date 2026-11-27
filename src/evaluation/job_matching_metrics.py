"""Evaluate skill-overlap ranking on held-out candidate IDs with explicit keyed joins."""
import csv, json, math
from collections import defaultdict
from pathlib import Path
from ..matching.skill_matcher import extract_skills
from ..matching.scoring import score_skills

def read_csv(path):
    with open(path,encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))

def ndcg(relevances,k=5):
    ranked=sorted(relevances,key=lambda x:x[0],reverse=True)[:k]
    ideal=sorted((x[1] for x in relevances),reverse=True)[:k]
    dcg=sum((2**rel-1)/math.log2(i+2) for i,(_,rel) in enumerate(ranked))
    idcg=sum((2**rel-1)/math.log2(i+2) for i,rel in enumerate(ideal))
    return dcg/idcg if idcg else 0.0

def main():
    root=Path("datasets/processed/job_matching")
    cv_rows=read_csv(root/"cv.csv"); job_rows=read_csv(root/"job.csv"); match_rows=read_csv(root/"matches.csv")
    cv={}; jobs={}
    for row in cv_rows:
        cid=row.get("candidate_id")
        if cid in cv and cv[cid].get("resume_text")!=row.get("resume_text"): raise ValueError(f"Conflicting candidate_id {cid}")
        cv[cid]=row
    for row in job_rows:
        jid=row.get("job_id")
        if jid in jobs and jobs[jid].get("job_description")!=row.get("job_description"): raise ValueError(f"Conflicting job_id {jid}")
        jobs[jid]=row
    groups=defaultdict(list); agreements=[]; missing_keys=0; test_candidates=set()
    for row in match_rows:
        if row.get("_split")!="test": continue
        cid,jid=row.get("candidate_id"),row.get("job_id")
        if cid not in cv or jid not in jobs: missing_keys+=1; continue
        test_candidates.add(cid)
        resume_skills=extract_skills(cv[cid].get("resume_text", ""))
        job_skills=extract_skills(jobs[jid].get("job_description", ""))
        score=score_skills(resume_skills,job_skills)["percentage"]/100
        source_skill=float(row.get("skill_score") or 0)
        agreements.append((score,source_skill))
        # Dataset labels are ordinal weak/medium/strong positive; no negative class is present.
        rel={"weak_positive":1,"medium_positive":2,"strong_positive":3}.get(row.get("label_strength"),0)
        groups[cid].append((score,rel))
    ndcgs=[ndcg(g,5) for g in groups.values() if len(g)>1]
    if agreements:
        mae=sum(abs(a-b) for a,b in agreements)/len(agreements)
        mx=sum(a for a,_ in agreements)/len(agreements); my=sum(b for _,b in agreements)/len(agreements)
        vx=sum((a-mx)**2 for a,_ in agreements); vy=sum((b-my)**2 for _,b in agreements)
        corr=sum((a-mx)*(b-my) for a,b in agreements)/math.sqrt(vx*vy) if vx and vy else None
    else: mae=corr=None
    result={"test_split":"candidate_id based; joins by candidate_id and job_id only","unique_test_candidates":len(test_candidates),"evaluated_candidate_job_pairs":len(agreements),"unmatched_ids":missing_keys,"source_skill_score_agreement":{"mae":mae,"pearson_correlation":corr,"note":"Agreement with the dataset's supplied skill_score component, not independent ground truth."},"ndcg_at_5_vs_source_label_strength":sum(ndcgs)/len(ndcgs) if ndcgs else None,"ranked_candidates":len(ndcgs),"precision_at_k":{"status":"not_informative","reason":"Every supplied label is positive; the data has no negative relevance class."}}
    out=Path("evaluation_results/job_matching_metrics.json"); out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
