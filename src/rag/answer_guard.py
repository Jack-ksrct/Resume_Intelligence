"""Deterministic, evidence-bounded guard for retrieval answers.

The 1.5B adapter sometimes answers "Not found" even when the retrieved resume
passage contains the requested fact. This module never invents content: when
the model refuses but the passages contain the question's terms, it returns a
short extractive answer made only of the matching resume sentences.
"""
from __future__ import annotations

import re

from ..inference.evidence_guard import is_instruction_text

REFUSAL_RE = re.compile(
    r"^(?:not\s+found|not\s+mentioned|not\s+(?:present|available|included|stated)"
    r"|no\s+(?:answer|information|evidence|matching\s+(?:answer|information))"
    r"|i\s+(?:could\s+not|can\s?not|did\s+not)\s+find"
    r"|i\s+don't\s+know|unknown)[\s\S]*$",
    re.IGNORECASE,
)
# The 1.5B adapter sometimes produces a hybrid refusal such as "Found not used"
# instead of "Not found". It carries no resume evidence and must not be shown.
DEGENERATE_RE = re.compile(
    r"^(?:found\s+not\s+used|not\s+used|not\s+applicable|n/?a|na|none)[\s\S]*$",
    re.IGNORECASE,
)
STOPWORDS = {
    "a", "an", "and", "any", "are", "about", "all", "as", "at", "be", "been",
    "candidate", "candidates", "can", "could", "describe", "described", "did",
    "do", "does", "done", "for", "find",
    "found", "from", "given", "has", "have", "how", "in", "include", "included",
    "includes", "is", "it", "list", "listed", "mention", "mentioned", "of", "on",
    "or", "our", "provide", "provides", "resume", "say", "says", "shown", "show",
    "state", "stated", "states", "tell", "that", "the", "their", "there", "this", "to",
    "was", "were", "what", "when", "where", "which", "who", "with", "your", "you",
}
# Generic section words are used only when the question has no specific term;
# otherwise "which projects mention Java?" would match every project line.
GENERIC_TERMS = {
    "project", "projects", "skill", "skills", "experience", "education",
    "certification", "certifications", "language", "languages", "company",
    "companies", "role", "roles", "details", "information", "work", "job",
}
TOKEN_RE = re.compile(r"[a-z0-9+#]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")

NOT_FOUND_MESSAGE = "Not found in the uploaded resume text."


def question_terms(question):
    """Return the content terms we will look for in retrieved passages."""
    tokens = TOKEN_RE.findall(str(question or "").casefold())
    content = {token for token in tokens if len(token) >= 2 and token not in STOPWORDS}
    specific = content - GENERIC_TERMS
    return specific or content


def extractive_answer(question, passages, max_sentences=3):
    """Quote up to three resume sentences that contain the question's terms."""
    terms = question_terms(question)
    if not terms:
        return ""
    project_question = bool(re.search(r"\bprojects?\b", str(question or ""), re.IGNORECASE))
    scored = []
    for passage in passages or []:
        for sentence in SENTENCE_RE.split(str(passage or "")):
            sentence = sentence.strip()
            if not sentence or is_instruction_text(sentence):
                continue
            folded = sentence.casefold()
            hits = sum(
                1 for term in terms
                if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", folded)
            )
            if hits and project_question and re.search(r"\bprojects?\b", folded):
                hits += 1
            if hits:
                scored.append((hits, sentence))
    if not scored:
        return ""
    scored.sort(key=lambda item: -item[0])
    chosen = []
    seen = set()
    for _, sentence in scored:
        key = sentence.casefold()
        if key in seen:
            continue
        seen.add(key)
        chosen.append(sentence)
        if len(chosen) >= max_sentences:
            break
    return "From your resume: " + " ".join(f"“{sentence}”" for sentence in chosen)


def _answer_has_support(text, question, passages):
    """Check that a generated answer is tied to the question or retrieved text."""
    folded = text.casefold()
    terms = question_terms(question)
    if terms and any(
        re.search(rf"(?<!\w){re.escape(term)}(?!\w)", folded) for term in terms
    ):
        return True
    # A quoted resume sentence is also valid support, even if the question used
    # different wording (for example "What is your name?" -> "Jack Christopher").
    for passage in passages or []:
        for sentence in SENTENCE_RE.split(str(passage or "")):
            sentence = sentence.strip().casefold()
            if len(sentence) >= 12 and sentence in folded:
                return True
    return not terms


def guard_answer(answer, question, passages):
    """Return an evidence-bounded answer; never surface injected instructions."""
    text = str(answer or "").strip()
    # A resume may contain prompt-injection text. It is never a fact, whether it
    # came from the model echoing the passage or from the extractive fallback.
    kept = [
        part.strip() for part in SENTENCE_RE.split(text)
        if part.strip() and not is_instruction_text(part)
    ]
    text = " ".join(kept)
    if is_instruction_text(question):
        # Never trust a generated answer to an injected question; quote only
        # non-instruction resume evidence, or refuse.
        return extractive_answer(question, passages) or NOT_FOUND_MESSAGE
    if (
        not text
        or REFUSAL_RE.match(text)
        or DEGENERATE_RE.match(text)
        or not _answer_has_support(text, question, passages)
    ):
        return extractive_answer(question, passages) or NOT_FOUND_MESSAGE
    return text
