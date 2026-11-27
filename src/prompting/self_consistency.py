import json
def run(prompt, generate, samples=3):
    answers=[generate(prompt) for _ in range(samples)]
    parsed=[]
    for answer in answers:
        try: parsed.append(json.loads(answer))
        except Exception: pass
    # Select the most frequently repeated normalized complete JSON; ties are deterministic.
    votes={}
    for obj in parsed:
        key=json.dumps(obj,sort_keys=True,ensure_ascii=False); votes[key]=votes.get(key,0)+1
    chosen=max(sorted(votes),key=votes.get) if votes else None
    return {"candidate_count":samples,"valid_json_count":len(parsed),"answer":json.loads(chosen) if chosen else answers[0],"candidates":answers}
