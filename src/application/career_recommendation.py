from ..matching.skill_matcher import extract_skills
def recommend(text, jobs):
    skills=extract_skills(text); results=[]
    from ..matching.job_matcher import match
    for job in jobs:
        score=match(text,job.get("description","")); results.append({"title":job.get("title","Unspecified"),"score":score["percentage"],"matched":score["matched"],"missing":score["missing"],"improvement":score.get("improvement",{}).get("items",[]),"evidence":{"resume_skills":skills}})
    return sorted(results,key=lambda r:r["score"],reverse=True)
