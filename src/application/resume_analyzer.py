from ..inference.profile_analysis import analyze_resume
from ..matching.skill_matcher import extract_skills
from ..rag.document_loader import load_document


def analyze_text(text, model, tokenizer, max_new_tokens=768):
    profile, failed_sections = analyze_resume(
        text, model, tokenizer, max_new_tokens=max_new_tokens
    )
    return {"profile": profile, "failed_sections": failed_sections, "skills": extract_skills(text)}


def analyze(path, model, tokenizer):
    docs = load_document(path)
    text = "\n".join(doc.page_content for doc in docs)
    return {**analyze_text(text, model, tokenizer), "source": str(path)}
