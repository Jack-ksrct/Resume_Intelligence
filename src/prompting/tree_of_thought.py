def compare_paths(skills, evidence, generate):
    paths=["technical specialist","data and analytics","engineering leadership"]
    results=[]
    for path in paths:
        prompt=f"Assess career path {path}. Give evidence and gaps; do not infer qualifications.\nSkills: {skills}\nEvidence: {evidence}"
        results.append({"path":path,"assessment":generate(prompt)})
    return results
