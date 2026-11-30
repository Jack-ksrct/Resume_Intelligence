"""Deterministic validity checks for extracted skill values.

The schema cleaner removes placeholders and duplicates, but it accepts any
non-empty string. Free-form PDF text can put a whole education line into a
skill list, and a "Languages:" line in a technical resume usually means
programming languages rather than spoken ones. These checks run in the
evidence guard before schema cleanup so only plausible, explicitly stated
skill values survive.
"""
from __future__ import annotations

import re

PROGRAMMING_LANGUAGES = {
    "python", "c", "c++", "c#", "java", "javascript", "typescript", "go",
    "golang", "rust", "ruby", "php", "swift", "kotlin", "scala", "r",
    "bash", "powershell", "html", "css", "sql", "matlab", "perl", "lua",
    "dart", "elixir", "erlang", "gleam", "clojure", "haskell", "julia",
    "objective c", "assembly", "shell", "groovy", "cobol", "fortran",
    "pascal", "prolog", "lisp", "scheme", "f#", "ocaml", "solidity",
}

SPOKEN_LANGUAGES = {
    "english", "tamil", "hindi", "telugu", "malayalam", "kannada",
    "marathi", "bengali", "punjabi", "gujarati", "urdu", "sanskrit",
    "persian", "farsi", "arabic", "chinese", "mandarin", "cantonese",
    "japanese", "korean", "spanish", "french", "german", "italian",
    "portuguese", "russian", "dutch", "polish", "turkish", "greek",
    "latin", "swahili", "hausa", "yoruba", "igbo", "amharic", "thai",
    "vietnamese", "indonesian", "malay", "filipino", "tagalog", "hebrew",
    "ukrainian", "czech", "hungarian", "romanian", "bulgarian", "serbian",
    "croatian", "slovak", "slovenian", "danish", "swedish", "norwegian",
    "finnish", "icelandic", "irish", "welsh", "catalan", "basque",
    "afrikaans", "nepali", "sinhala", "burmese", "khmer", "lao", "pashto",
    "kurdish", "uzbek", "kazakh", "mongolian",
}

PROFICIENCY_RE = re.compile(
    r"\b(?:native|fluent|bilingual|mother tongue|beginner|intermediate|"
    r"advanced|proficient|conversational|elementary|a1|a2|b1|b2|c1|c2)\b",
    re.IGNORECASE,
)
SCHOOL_RE = re.compile(
    r"\b(?:university|college|institute|school|academy|polytechnic|matric|"
    r"higher secondary|hr\.?\s*sec|deemed|affiliated)\b",
    re.IGNORECASE,
)
DATE_RE = re.compile(
    r"\b(?:19|20)\d{2}\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b",
    re.IGNORECASE,
)
CONTACT_RE = re.compile(r"@|https?://|www\.|\.pdf\b|\.docx?\b", re.IGNORECASE)
BULLET_RE = re.compile(r"[•●▪◦]")
ACTION_PHRASE_RE = re.compile(
    r"^(?:led|develop(?:ed|ing)|implement(?:ed|ing)|conduct(?:ed|ing)|"
    r"collaborat(?:ed|ing)|automat(?:ed|ing)|mentor(?:ed|ing)|streamlin(?:ed|ing)|"
    r"assist(?:ed|ing)|refin(?:ed|ing)|creat(?:ed|ing)|built|build|design(?:ed|ing)|"
    r"analy(?:zed|sing)|reduc(?:ed|ing)|improv(?:ed|ing)|enhanc(?:ed|ing)|"
    r"foster(?:ed|ing)|promot(?:ed|ing)|provid(?:ed|ing)|cut(?:ting)|"
    r"deliver(?:ed|ing)|translat(?:ed|ing)|transform(?:ed|ing)|increas(?:ed|ing)|"
    r"decreas(?:ed|ing))\b",
    re.IGNORECASE,
)

MAX_SKILL_CHARS = 60
MAX_SKILL_WORDS = 7
MAX_TOKEN_CHARS = 26


def normalize_label(value):
    """Fold a skill/language label for controlled-vocabulary comparison."""
    text = re.sub(r"\s+", " ", str(value or "")).strip().casefold()
    text = re.sub(r"\s*\d+(?:\.\d+)*\s*$", "", text)
    return text.strip(" .;,:-")


def is_programming_language(value):
    """True for names like Python, C++ or Java (not for spoken languages)."""
    return normalize_label(value) in PROGRAMMING_LANGUAGES


def is_plausible_skill(value):
    """Reject concatenated resume text, education rows and contact details."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if not text or len(text) > MAX_SKILL_CHARS:
        return False
    words = text.split()
    if len(words) > MAX_SKILL_WORDS:
        return False
    if SCHOOL_RE.search(text) or DATE_RE.search(text):
        return False
    if re.search(r"\d", text) or ACTION_PHRASE_RE.match(text):
        return False
    if CONTACT_RE.search(text) or BULLET_RE.search(text):
        return False
    # PDF extraction often glues words together ("PythonPandas", "ErodePerformed").
    return not any(len(word) > MAX_TOKEN_CHARS for word in words)


def is_spoken_language_entry(value, proficiency=None):
    """Accept only real spoken languages, never programming language names."""
    if isinstance(value, dict):
        proficiency = value.get("proficiency") if proficiency is None else proficiency
        value = value.get("language")
    if not is_plausible_skill(value):
        return False
    if is_programming_language(value):
        return False
    if normalize_label(value) in SPOKEN_LANGUAGES:
        return True
    return bool(proficiency and PROFICIENCY_RE.search(str(proficiency)))
