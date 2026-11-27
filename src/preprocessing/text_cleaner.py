"""Conservative resume text cleaning; retain technical punctuation and dates."""
import re
import unicodedata

CONTACT_PATTERNS = [
    re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    re.compile(r"(?<!\w)(?:\+?\d[\d ().-]{7,}\d)(?!\w)"),
    re.compile(r"(?i)https?://\S+|www\.\S+"),
]
ADDRESS_LINE = re.compile(r"(?im)^\s*(?:home\s+)?(?:mailing\s+)?(?:street\s+)?address\s*[:\-].*$|^\s*location\s*[:\-].*$")

def clean_text(text: str, anonymize_contacts: bool = True) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).replace("\x00", " ")
    # Replace isolated UTF-16 surrogates from imperfect JSON annotations while keeping valid Unicode.
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if anonymize_contacts:
        for pattern in CONTACT_PATTERNS:
            text = pattern.sub("[REDACTED]", text)
        text = ADDRESS_LINE.sub("[REDACTED]",text)
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def sanitize_target(value):
    """Redact contact strings recursively without altering numeric JSON fields."""
    if isinstance(value,str): return clean_text(value)
    if isinstance(value,list): return [sanitize_target(item) for item in value]
    if isinstance(value,dict): return {key:sanitize_target(item) for key,item in value.items()}
    return value
