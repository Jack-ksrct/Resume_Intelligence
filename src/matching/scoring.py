def normalize_skill(s): return " ".join(str(s).lower().replace("&","and").split())

def score_skills(resume_skills, required_skills):
    have={normalize_skill(s) for s in resume_skills}; req={normalize_skill(s) for s in required_skills}
    matched=sorted(have & req); missing=sorted(req-have)
    return {"matched":matched,"missing":missing,"percentage":round(100*len(matched)/len(req),2) if req else 0.0,"denominator":len(req)}
