def run(text, retrieve, generate):
    evidence=retrieve(text)
    action_summary={"action":"retrieve_resume_sections","evidence_chars":len(evidence)}
    result=generate("Use retrieved evidence only. If unsupported, say unknown.\n"+evidence)
    return {"trace":[action_summary,{"action":"generate_analysis"}],"answer":result}
