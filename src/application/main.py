"""Educational resume support CLI; outputs are not hiring decisions."""
import argparse, csv, json
from pathlib import Path
from ..rag.document_loader import load_document
from ..matching.job_matcher import match
from ..matching.skill_matcher import extract_skills
from ..inference.finetuned_inference import load_finetuned, generate

def read_resume(path): return "\n".join(d.page_content for d in load_document(path))

def main():
    p=argparse.ArgumentParser(prog="resume-llm"); sub=p.add_subparsers(dest="cmd",required=True)
    for cmd in ("analyze","skills","improve","prompts"): q=sub.add_parser(cmd); q.add_argument("resume")
    q=sub.add_parser("job"); q.add_argument("job_description")
    q=sub.add_parser("match"); q.add_argument("resume"); q.add_argument("job_description")
    q=sub.add_parser("ask"); q.add_argument("resume"); q.add_argument("question")
    q=sub.add_parser("career"); q.add_argument("resume"); q.add_argument("jobs_file",help="CSV with title,description columns")
    a=p.parse_args()
    if a.cmd=="job":
        text=Path(a.job_description).read_text(encoding="utf-8"); model,tok=load_finetuned()
        print(generate("Extract title, required skills, preferred skills, qualifications and experience requirements as JSON.\n"+text,model,tok)); return
    text=read_resume(a.resume)
    if a.cmd=="skills": print(json.dumps({"skills":extract_skills(text)},indent=2)); return
    if a.cmd=="match":
        job=Path(a.job_description).read_text(encoding="utf-8")
        score=match(text,job); model,tok=load_finetuned()
        evidence=generate("Based only on the resume and job description, identify relevant experience and projects and explain the skills that match or are absent. Do not calculate or invent a percentage. Quote concise supporting evidence.\nRESUME:\n"+text+"\nJOB DESCRIPTION:\n"+job,model,tok)
        score["relevant_experience_and_projects"]=evidence
        print(json.dumps(score,indent=2,ensure_ascii=False)); return
    if a.cmd=="career":
        with open(a.jobs_file,encoding="utf-8-sig",newline="") as f: jobs=list(csv.DictReader(f))
        from .career_recommendation import recommend
        print(json.dumps(recommend(text,jobs),indent=2)); return
    model,tok=load_finetuned()
    if a.cmd=="analyze":
        from .resume_analyzer import analyze_text
        print(json.dumps(analyze_text(text,model,tok),indent=2,ensure_ascii=False)); return
    if a.cmd=="prompts":
        from ..prompting.zero_shot import prompt as zero
        from ..prompting.one_shot import prompt as one
        from ..prompting.few_shot import prompt as few
        from ..prompting.chain_of_thought import prompt as cot
        from ..prompting.self_consistency import run as consistency
        from ..prompting.react import run as react
        from ..prompting.tree_of_thought import compare_paths
        from ..rag.vector_store import build_index
        docs=load_document(a.resume); store=build_index(docs)
        def retrieve(query): return "\n\n".join(d.page_content for d in store.similarity_search(query,k=4))
        outputs={"zero_shot":generate(zero(text),model,tok),"one_shot":generate(one(text),model,tok),"few_shot":generate(few(text),model,tok),"concise_reasoning":generate(cot(text),model,tok),"self_consistency":consistency(zero(text),lambda value:generate(value,model,tok),samples=3),"react":react(text,retrieve,lambda value:generate(value,model,tok)),"tree_of_thought":compare_paths(extract_skills(text),text,lambda value:generate(value,model,tok))}
        print(json.dumps(outputs,indent=2,ensure_ascii=False)); return
    if a.cmd=="ask":
        docs=load_document(a.resume)
        from ..rag.retriever import answer_question
        print(answer_question(docs,a.question,model,tok)); return
    if a.cmd=="improve": prompt="Suggest a truthful professional summary, improved bullet points, relevant missing keywords, skill development suggestions and formatting recommendations. Never invent experience or qualifications.\n"+text
    else: raise ValueError(f"Unsupported command: {a.cmd}")
    print(generate(prompt,model,tok))

if __name__=="__main__": main()
