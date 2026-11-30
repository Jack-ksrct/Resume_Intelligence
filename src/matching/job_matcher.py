import re

from .skill_matcher import extract_skills
from .scoring import score_skills

IMPROVEMENT_THRESHOLD = 90.0
MAX_SUGGESTIONS = 8

ROLE_TERMS = (
    "data analyst", "senior data analyst", "data scientist", "data engineer",
    "machine learning engineer", "software engineer", "frontend developer",
    "backend developer", "full stack developer", "product manager",
)


def _detect_roles(text):
    folded = str(text or "").casefold()
    return sorted(
        term for term in ROLE_TERMS
        if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", folded)
    )

SKILL_GROUPS = (
    (
        "Programming languages",
        {"python", "java", "javascript", "typescript", "c++", "c#", "go", "golang", "rust", "ruby", "php", "swift", "kotlin", "scala", "r", "bash", "powershell", "html", "css"},
    ),
    (
        "Frameworks & AI",
        {"pytorch", "tensorflow", "keras", "scikit-learn", "transformers", "langchain", "react", "node.js", "express", "django", "flask", "fastapi", "spring", ".net"},
    ),
    (
        "Data & analytics",
        {"sql", "pandas", "numpy", "scipy", "xgboost", "lightgbm", "spark", "pyspark", "hadoop", "excel", "power bi", "tableau", "looker", "postgresql", "mysql", "sqlite", "oracle", "sql server", "mongodb", "redis", "cassandra", "dynamodb", "snowflake", "bigquery"},
    ),
    (
        "Tools & platforms",
        {"aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible", "git", "github actions", "jenkins", "linux", "airflow", "mlflow"},
    ),
    (
        "People & work skills",
        {"communication", "leadership", "teamwork", "collaboration", "problem solving", "critical thinking", "time management", "adaptability", "mentoring"},
    ),
)

AREA_ADVICE = {
    "Programming languages": "add a short bullet showing where you used it, if truthful",
    "Frameworks & AI": "add a project or work bullet naming what you built with it, if truthful",
    "Data & analytics": "add a bullet showing the data task or tool you used, if truthful",
    "Tools & platforms": "add a bullet showing how you used it in a role or project, if truthful",
    "People & work skills": "add a brief example from a role or project, if truthful",
    "Other skills": "add a concise, truthful example in the relevant section",
}


def _skill_area(skill):
    folded = skill.strip().casefold()
    for area, terms in SKILL_GROUPS:
        if folded in terms:
            return area
    return "Other skills"


def build_improvement_suggestions(score, threshold=IMPROVEMENT_THRESHOLD, max_items=MAX_SUGGESTIONS):
    """Build grounded next steps only when the role brief has detectable gaps.

    Suggestions use only skills detected by the lexical matcher. They never
    claim that the candidate has a missing skill, and they do not alter the
    score. An empty job skill set is not a gap, so it gets a clear notice
    instead of an empty "below threshold" suggestion panel.
    """
    percentage = float(score.get("percentage") or 0)
    denominator = int(score.get("denominator") or 0)
    missing = [str(item).strip() for item in score.get("missing", []) if str(item).strip()]
    matched = [str(item).strip() for item in score.get("matched", []) if str(item).strip()]
    if denominator == 0:
        roles = [str(item).strip() for item in score.get("role_overlap", []) if str(item).strip()]
        notice = (
            "No recognizable skill terms were found in the role brief. Add skills "
            "such as Python, SQL, Docker or communication to see grounded gaps; "
            "no suggestion can be made from an empty set."
        )
        if roles:
            notice = (
                f"Your resume already lists “{roles[0]}”, which matches the role in the brief. "
                "This score measures skill terms, not job titles; add tools such as SQL, "
                "Python or Power BI to make the overlap concrete."
            )
        return {
            "triggered": False, "threshold": threshold, "percentage": percentage,
            "items": [], "notice": notice,
        }
    if percentage >= threshold:
        return {
            "triggered": False, "threshold": threshold, "percentage": percentage,
            "items": [], "notice": None,
        }

    items = []
    if matched:
        items.append("Keep " + ", ".join(matched[:4]) + " prominent; these skills are already detected in your resume.")
    if not missing:
        items.append(
            "No job skills were detected by the lexical matcher. Review the role brief manually; "
            "no grounded skill suggestion can be made."
        )
    else:
        shown = missing[:max_items]
        for skill in shown:
            advice = AREA_ADVICE[_skill_area(skill)]
            items.append(
                f"{skill} — {advice}. If you have not used it, list it as a learning goal "
                "instead of resume experience."
            )
        if len(missing) > len(shown):
            items.append(
                f"Another {len(missing) - len(shown)} missing skills are not shown. "
                "Review the full gap list above before editing your resume."
            )
    return {
        "triggered": True,
        "threshold": threshold,
        "percentage": percentage,
        "basis": "missing skills detected in the job brief",
        "items": items,
        "notice": None,
    }


def _sentences(text):
    """Return readable resume/job sentences without changing their wording."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", clean) if part.strip()]


def build_evidence_summary(score, resume_text, job_text, max_quotes=2):
    """Summarize a comparison using only detected terms and exact resume text.

    The model is deliberately not used here: its job-brief summaries can invent
    responsibilities and tools that appear in neither document. This summary
    reports only lexical matches, lexical gaps, role overlap and quoted resume
    sentences, and it never recalculates or changes the score.
    """
    matched = [str(item).strip() for item in score.get("matched", []) if str(item).strip()]
    missing = [str(item).strip() for item in score.get("missing", []) if str(item).strip()]
    roles = [str(item).strip() for item in score.get("role_overlap", []) if str(item).strip()]
    lines = []
    if matched:
        lines.append("Your resume contains the detected skill terms: " + ", ".join(matched) + ".")
    else:
        lines.append("No skill terms from the role brief were detected in your resume.")
    if missing:
        lines.append(
            "The role brief mentions " + ", ".join(missing)
            + "; these terms were not detected in your resume."
        )
    if roles:
        lines.append("Both texts mention the role: " + ", ".join(roles) + ".")
    if not matched and not missing and not roles:
        lines.append("No comparable skill or role terms were detected, so no grounded comparison can be made.")
    terms = [term.casefold() for term in matched + roles]
    quotes = []
    for sentence in _sentences(resume_text):
        folded = sentence.casefold()
        if any(term in folded for term in terms) and sentence not in quotes:
            quotes.append(sentence)
        if len(quotes) >= max_quotes:
            break
    if quotes:
        lines.append("Resume evidence: " + " ".join(f"“{item}”" for item in quotes))
    return " ".join(lines)


def match(resume_text, job_text):
    req = extract_skills(job_text)
    have = extract_skills(resume_text)
    result = {
        "resume_skills": have,
        "job_skills": req,
        **score_skills(have, req),
        "role_overlap": sorted(set(_detect_roles(resume_text)) & set(_detect_roles(job_text))),
        "note": "Lexical skill overlap; not a hiring decision.",
    }
    result["improvement"] = build_improvement_suggestions(result)
    return result
