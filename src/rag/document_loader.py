import re
from pathlib import Path


BULLET_RE = re.compile(r"\s*[\ufffd\u2022\u25cf\u25aa\u25e6]\s*")
FOOTER_RE = re.compile(r"^www\..*powered by\s*$", re.IGNORECASE)
HEADINGS = {
    "PROFILE", "SUMMARY", "SKILLS", "EDUCATION", "EXPERIENCE",
    "WORK EXPERIENCE", "PROJECTS", "LANGUAGES", "KEY ACHIEVEMENTS",
    "AWARDS", "CERTIFICATIONS",
}
CONTACT_RE = re.compile(r"^(?:\+|\d[\d\-\s()]{7,})|linkedin\.com|github\.com|www\.", re.IGNORECASE)
DEGREE_RE = re.compile(
    r"\b(?:bachelor|master|b\.?s\.?|m\.?s\.?|ph\.?d\.?|associate|diploma)\b",
    re.IGNORECASE,
)
ACTION_RE = re.compile(
    r"^(?:developed|implemented|conducted|collaborated|streamlined|assisted|led|refined|"
    r"automated|mentored|created|analyzed|reduced|improved|enhanced|provided|communicated|"
    r"designed|built|managed|delivered|transform(?:ed|ing)|drove|owned)\b",
    re.IGNORECASE,
)
CONTINUATION_WORDS = {
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on",
    "or", "the", "to", "with", "via", "per", "across", "through", "during",
}


def _is_heading(line):
    value = line.strip()
    return value.upper() in HEADINGS or bool(re.fullmatch(r"[A-Z][A-Z /&]{3,}", value))


def _is_contact_or_date(line):
    value = line.strip()
    if "|" in value or CONTACT_RE.search(value):
        return True
    month = r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|present|current"
    return bool(re.search(r"\b(?:19|20)\d{2}\b", value, re.IGNORECASE) and re.search(rf"\b(?:{month})\b", value, re.IGNORECASE))


def _last_word(line):
    words = line.split()
    if not words:
        return ""
    return re.sub(r"[^A-Za-z-]", "", words[-1]).casefold()


def _looks_like_label(line):
    value = line.strip()
    if not value or len(value.split()) > 8:
        return False
    if _is_heading(value) or _is_contact_or_date(value) or value.endswith((".", ":", "|", ";")):
        return True
    last = _last_word(value)
    return last not in CONTINUATION_WORDS and not last.endswith("ing")


def _should_join(previous, current):
    if not previous:
        return False
    if previous.rstrip().casefold().endswith(("github:", "url:", "linkedin:")) and CONTACT_RE.search(current):
        return True
    if previous.rstrip().endswith((".", ":", "|", ";")):
        return False
    if _is_heading(previous):
        return False
    if _is_heading(current) or _is_contact_or_date(current):
        return False
    last = _last_word(previous)
    if not DEGREE_RE.search(previous) and len(previous.split()) <= 8 and ACTION_RE.match(current):
        return False
    if re.match(r"^[a-z]", current):
        return True
    if DEGREE_RE.search(previous):
        return True
    return last in CONTINUATION_WORDS or last.endswith("ing") or not _looks_like_label(current)


def join_wrapped_lines(lines):
    """Rejoin visual line wraps while keeping headings and short labels separate."""
    joined = []
    for line in lines:
        if joined and _should_join(joined[-1], line):
            joined[-1] = joined[-1].rstrip() + " " + line.lstrip()
        else:
            joined.append(line)
    return joined


def normalize_pdf_text(text):
    """Restore line structure lost by PDF bullets, glyphs and visual wrapping."""
    clean = str(text or "").replace("\xa0", " ")
    clean = BULLET_RE.sub("\n", clean)
    clean = re.sub(r"[ \t]+\n", "\n", clean)
    lines = [line.strip() for line in clean.splitlines()]
    lines = [line for line in lines if line and not FOOTER_RE.match(line)]
    return "\n".join(join_wrapped_lines(lines))


def load_document(path):
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader

        docs = PyPDFLoader(str(path)).load()
        text = normalize_pdf_text("\n".join(item.page_content for item in docs))
        from langchain_core.documents import Document

        return [Document(page_content=text, metadata={"source": str(path)})]
    if suffix == ".docx":
        from langchain_community.document_loaders import Docx2txtLoader
        from docx import Document
        from langchain_core.documents import Document as LCDoc

        loaded = Docx2txtLoader(str(path)).load()
        doc = Document(str(path))
        table_blocks = [" | ".join(c.text.strip() for c in row.cells) for table in doc.tables for row in table.rows]
        text = loaded[0].page_content + (("\n" + "\n".join(table_blocks)) if table_blocks else "")
        return [LCDoc(page_content=text, metadata={"source": str(path)})]
    raise ValueError("Only PDF and DOCX resumes are supported")
