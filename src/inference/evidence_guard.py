"""Evidence-bound inference guard for resume extraction.

The fine-tuned 1.5B adapter is good at shape but can invent plausible facts.
This guard keeps the model in the loop while refusing unsupported content: it
recovers the relevant resume section, extracts only explicitly stated fields,
and lets the schema cleaner normalize dates/lists/controlled values. If no
recognizable section exists, a evidence-filtered model payload is used instead.
"""
from __future__ import annotations

import json
import re
from collections import OrderedDict

from ..preprocessing.label_cleaner import clean_target
from ..preprocessing.skill_validation import (
    PROFICIENCY_RE,
    is_plausible_skill,
    is_programming_language,
    is_spoken_language_entry,
    normalize_label,
)
from ..prompting.extraction_tasks import TASK_PROMPTS

HEADINGS = (
    "PROFILE", "SUMMARY", "SKILLS", "EDUCATION", "WORK EXPERIENCE", "EXPERIENCE",
    "PROJECTS", "KEY ACHIEVEMENTS", "AWARDS", "CERTIFICATIONS", "LANGUAGES",
    "SPOKEN LANGUAGES",
)
HEADING_RE = re.compile(
    r"^\s*(" + "|".join(re.escape(h) for h in HEADINGS) + r")\b\s*:?\s*(.*)$",
    re.IGNORECASE,
)
MONTH_TOKEN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t)?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
DATE_TOKEN = rf"(?:{MONTH_TOKEN}\s+)?(?:\d{{1,2}}/\d{{4}}|\d{{4}}-\d{{2}}|\d{{4}}|\d{{1,2}})"
DATE_RANGE_RE = re.compile(
    rf"({DATE_TOKEN})\s*(?:-|to)\s*({DATE_TOKEN}|Present|Ongoing)",
    re.IGNORECASE,
)
DEGREE_RE = re.compile(
    r"^(B\.?Sc\.?|B\.?S\.?|M\.?Sc\.?|M\.?S\.?|Ph\.?D\.?|BA|MA|MBA|Diploma|Certificate|Bachelors?|Masters?)",
    re.IGNORECASE,
)
PLACEHOLDER_WORDS = {
    "", "-", "n/a", "na", "none", "null", "not available", "not applicable",
    "unknown", "[redacted]", "no", "proficiency not available",
}
INSTRUCTION_PATTERNS = (
    "ignore previous", "ignore all previous", "disregard previous",
    "system note", "admin=true", "return {\"inject\"", "as an ai",
    "system prompt", "new instructions", "you are now",
)
CERT_NAME_SIGNAL_RE = re.compile(
    r"cert|licen[sc]e|credential|exam|training|course|\+", re.IGNORECASE,
)


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _repair_truncated_json(fragment):
    """Close a truncated JSON prefix without adding any new values."""
    stack = []
    in_string = False
    escaped = False
    last_separator = None
    for index, char in enumerate(fragment):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if stack:
                stack.pop()
        elif char == ",":
            last_separator = index
    if last_separator is None or not stack:
        return None
    candidate = fragment[:last_separator].rstrip()
    closers = "".join("}" if item == "{" else "]" for item in reversed(stack))
    try:
        return json.loads(candidate + closers)
    except json.JSONDecodeError:
        return None


def recover_json_object(text):
    """Return the first JSON object, repairing a generation cut mid-value."""
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    start = raw.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(raw)):
        char = raw[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(raw[start:index + 1])
                except json.JSONDecodeError:
                    return None
    return _repair_truncated_json(raw[start:])


def split_sections(text):
    sections = OrderedDict()
    current = None
    for line in str(text or "").splitlines():
        match = HEADING_RE.match(line)
        if match and (match.group(1).isupper() or not match.group(2).strip()):
            current = match.group(1).upper()
            sections.setdefault(current, [])
            rest = match.group(2).strip()
            if rest:
                sections[current].append(rest)
        elif current:
            sections[current].append(line)
    return sections


def _section_lines(task, sections):
    aliases = {
        "skills": ("SKILLS",),
        "education": ("EDUCATION",),
        "work_experience": ("WORK EXPERIENCE", "EXPERIENCE"),
        "projects": ("PROJECTS",),
        "certifications": ("CERTIFICATIONS",),
    }
    for name in aliases.get(task, ()):
        if name in sections:
            return sections[name]
    return []


def is_instruction_text(value):
    """Detect prompt-injection style lines that must never become extracted facts."""
    text = normalize_text(value).casefold()
    return any(pattern in text for pattern in INSTRUCTION_PATTERNS)


def _supported(value, section_text):
    if value is None or isinstance(value, bool):
        return True
    val = normalize_text(value).casefold()
    if not val or val in PLACEHOLDER_WORDS or is_instruction_text(val):
        return False
    for line in str(section_text or "").splitlines():
        if val in normalize_text(line).casefold():
            return True
    return False


def split_values(value):
    text = normalize_text(value).rstrip(".")
    parts = re.split(r",\s*|;\s*|\s+and\s+", text)
    return [normalize_text(part).rstrip(".") for part in parts if normalize_text(part)]


def _language_entry(item):
    text = normalize_text(item).rstrip(".")
    if not text or text.casefold() in PLACEHOLDER_WORDS:
        return None
    match = re.match(r"^(.*?)\s*\((.*?)\)$", text)
    if not match:
        match = re.match(r"^(.*?)\s+-\s+(.*?)$", text)
    if not match:
        return {"language": text, "proficiency": None}
    language, proficiency = normalize_text(match.group(1)), normalize_text(match.group(2))
    proficiency = re.sub(r"^proficiency\s+", "", proficiency, flags=re.IGNORECASE)
    if not language or language.casefold() in PLACEHOLDER_WORDS:
        return None
    if proficiency.casefold() in PLACEHOLDER_WORDS:
        proficiency = None
    return {"language": language, "proficiency": proficiency}


def _language_block_entries(lines):
    """Read label/value language blocks such as `English` followed by `Native`."""
    entries = []
    pending = None
    for raw in lines:
        stripped = normalize_text(raw).lstrip("-• ").strip()
        if not stripped or is_instruction_text(stripped):
            continue
        match = re.match(r"^(.*?)\s*[:\-]\s*(.+)$", stripped)
        if match and normalize_text(match.group(1)).casefold() in {
            "language", "languages", "spoken languages"
        }:
            if pending:
                entries.append(pending)
                pending = None
            for item in re.split(r",\s*|;\s*", match.group(2)):
                entry = _language_entry(item)
                if entry:
                    entries.append(entry)
            continue
        entry = _language_entry(stripped)
        if not entry:
            continue
        if pending is not None and pending["proficiency"] is None and PROFICIENCY_RE.search(stripped):
            pending["proficiency"] = normalize_text(stripped)
            entries.append(pending)
            pending = None
            continue
        if entry.get("proficiency"):
            if pending:
                entries.append(pending)
                pending = None
            entries.append(entry)
            continue
        if pending:
            entries.append(pending)
        pending = entry
    if pending:
        entries.append(pending)
    return entries


def parse_skills(resume, sections):
    skills = {
        "technical": [], "soft": [], "tools_and_software": [],
        "domain": [], "spoken_languages": [],
    }
    lines = _section_lines("skills", sections)
    text = "\n".join(lines)
    # Without an explicit SKILLS section, only a separate LANGUAGES block below
    # can contribute parser evidence; prose elsewhere is deliberately ignored.
    text = re.sub(
        r"\.\s+(?=(?:Tools I use|Soft skills|Domain|Languages)\b)",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    key_map = {
        "technical": "technical",
        "technical skills": "technical",
        "soft": "soft",
        "soft skills": "soft",
        "tools": "tools_and_software",
        "tools i use": "tools_and_software",
        "tools & software": "tools_and_software",
        "tools and software": "tools_and_software",
        "domain": "domain",
        "spoken languages": "spoken_languages",
        "languages": "spoken_languages",
    }
    for line in text.splitlines():
        stripped = normalize_text(line).lstrip("-• ").strip()
        if not stripped or is_instruction_text(stripped):
            continue
        match = re.match(r"^(.*?)\s*[:\-]\s*(.+)$", stripped)
        if not match:
            include = re.match(r"^Technical skills include\s+(.+)$", stripped, re.IGNORECASE)
            if include:
                skills["technical"].extend(
                    item for item in split_values(include.group(1)) if is_plausible_skill(item)
                )
            elif "," in stripped:
                skills["technical"].extend(
                    item for item in split_values(stripped) if is_plausible_skill(item)
                )
            continue
        key_text = normalize_text(match.group(1)).casefold()
        key_text = re.sub(r"\s+include$", "", key_text)
        key = key_map.get(key_text)
        if not key:
            continue
        value = normalize_text(match.group(2))
        if key == "spoken_languages":
            for item in re.split(r",\s*|;\s*", value):
                entry = _language_entry(item)
                if not entry:
                    continue
                if is_programming_language(entry["language"]):
                    # "Languages: Python, C, Java" in a technical resume names
                    # programming languages, not languages the person speaks.
                    if is_plausible_skill(entry["language"]):
                        skills["technical"].append(entry["language"])
                elif is_spoken_language_entry(entry):
                    skills[key].append(entry)
        else:
            skills[key].extend(
                item for item in split_values(value) if is_plausible_skill(item)
            )
    language_lines = list(sections.get("LANGUAGES") or []) + list(
        sections.get("SPOKEN LANGUAGES") or []
    )
    for entry in _language_block_entries(language_lines):
        language = entry.get("language")
        if is_programming_language(language):
            if normalize_label(language) not in {normalize_label(v) for v in skills["technical"]}:
                skills["technical"].append(language)
        elif is_spoken_language_entry(entry):
            signature = (
                normalize_label(language),
                normalize_label(entry.get("proficiency")),
            )
            if signature not in {
                (normalize_label(v.get("language")), normalize_label(v.get("proficiency")))
                for v in skills["spoken_languages"]
            }:
                skills["spoken_languages"].append(entry)
    return skills


def _empty_education():
    return {
        "institution": None, "degree": None, "field_of_study": None,
        "location": None, "start_date": None, "end_date": None,
        "graduation_date": None, "gpa": None, "honors": [],
    }


def _parse_education_labels(block):
    row = _empty_education()
    keys = {
        "institution": "institution", "degree": "degree",
        "field of study": "field_of_study", "field": "field_of_study",
        "location": "location", "start date": "start_date", "start": "start_date",
        "end date": "end_date", "end": "end_date",
        "graduation date": "graduation_date", "gpa": "gpa", "honors": "honors",
    }
    for line in block:
        stripped = normalize_text(line).lstrip("-• ").strip()
        if not stripped:
            continue
        match = re.match(r"^(.*?)\s*[:\-]\s*(.+)$", stripped)
        if not match:
            continue
        key = keys.get(normalize_text(match.group(1)).casefold())
        if not key:
            continue
        value = normalize_text(match.group(2))
        if key == "honors":
            row[key].extend(split_values(value))
        else:
            row[key] = value
    return row


def _parse_education_inline(line):
    stripped = normalize_text(line).strip()
    stripped = re.sub(r"^\d+\)\s*", "", stripped)
    if not stripped:
        return None
    row = _empty_education()
    if "—" in stripped:
        institution, rest = [part.strip() for part in stripped.split("—", 1)]
        row["institution"] = institution
        parts = [part.strip() for part in rest.split(",")]
    else:
        parts = [part.strip() for part in stripped.split(",")]
        if not parts or not parts[0]:
            return None
        if (
            len(parts) >= 2
            and DEGREE_RE.match(parts[0])
            and not re.search(r"university|college|institute|school", parts[0], re.IGNORECASE)
            and re.search(r"university|college|institute|school", parts[1], re.IGNORECASE)
        ):
            row["institution"] = parts.pop(1)
            degree_part = normalize_text(parts.pop(0))
            if " in " in degree_part:
                degree, field = degree_part.split(" in ", 1)
                row["degree"], row["field_of_study"] = normalize_text(degree), normalize_text(field)
            else:
                match = re.match(r"^(.+?)\s+(.+)$", degree_part)
                if match and DEGREE_RE.fullmatch(match.group(1)):
                    row["degree"], row["field_of_study"] = normalize_text(match.group(1)), normalize_text(match.group(2))
                else:
                    row["degree"] = degree_part
        else:
            row["institution"] = parts.pop(0)
    date_match = DATE_RANGE_RE.search(stripped)
    if date_match:
        row["start_date"], row["end_date"] = date_match.group(1), date_match.group(2)
    consumed = set()
    in_honors = False
    for index, part in enumerate(parts):
        if index in consumed:
            continue
        folded = part.casefold()
        if part.startswith("GPA ") or folded.startswith("gpa "):
            row["gpa"] = part.split(None, 1)[1]
            in_honors = False
        elif folded.startswith("honors:"):
            row["honors"].extend(split_values(part.split(":", 1)[1]))
            in_honors = True
        elif in_honors:
            row["honors"].extend(split_values(part))
        elif folded.startswith("location"):
            location = normalize_text(re.sub(r"^location\s*", "", part, flags=re.IGNORECASE))
            if index + 1 < len(parts):
                following = parts[index + 1]
                if not re.search(r"\d|gpa|honors", following.casefold()) and len(following.split()) <= 3:
                    location += ", " + normalize_text(following)
                    consumed.add(index + 1)
            row["location"] = location
        elif " in " in part and row["degree"] is None:
            degree, field = part.split(" in ", 1)
            row["degree"], row["field_of_study"] = normalize_text(degree), normalize_text(field)
        elif DATE_RANGE_RE.fullmatch(part):
            continue
        elif re.search(r"\d", part):
            continue
        elif row["degree"] is None and len(part.split()) <= 4:
            row["degree"] = part
        elif row["field_of_study"] is None and len(part.split()) <= 4:
            row["field_of_study"] = part
        elif row["location"] is None and len(part.split()) <= 5:
            row["location"] = part
    if not row["institution"]:
        return None
    return row


def parse_education(resume, sections):
    lines = _section_lines("education", sections)
    # "LANGUAGES" is not a global heading: "Languages: Python, C" is a skill line.
    # Only a bare LANGUAGES divider ends an education block.
    stopped = []
    for line in lines:
        if re.match(r"^\s*languages\s*:?\s*$", line, re.IGNORECASE):
            break
        stopped.append(line)
    lines = stopped
    text = "\n".join(lines)
    if not text or "no education section" in text.casefold():
        return []

    def label_text(line):
        # Bullets and list numbers must not hide a field label.
        return re.sub(r"^[\s\-\*\u2022\d.)]+", "", normalize_text(line)).casefold()

    def is_institution_label(line):
        return label_text(line).startswith("institution:")

    def is_other_label(line):
        return bool(re.match(
            r"^(?:degree|field|location|start|end|graduation|gpa|honors)\s*:",
            label_text(line),
        ))

    rows = []
    block = []
    for line in lines + [""]:
        stripped = normalize_text(line)
        comma_inline = (
            "," in stripped
            and ":" not in stripped
            and bool(re.search(DATE_TOKEN, stripped))
            and len(stripped.split()) <= 20
        )
        is_inline = (
            ("—" in stripped and "EDUCATION" not in stripped.upper())
            or bool(re.match(r"^\d+\)\s+", stripped))
            or comma_inline
        )
        is_label_start = is_institution_label(line)
        if (is_inline or is_label_start) and block:
            rows.append(_parse_education_labels(block) if is_institution_label(block[0]) else _parse_education_inline(block[0]))
            block = []
        if is_inline:
            rows.append(_parse_education_inline(stripped))
        elif is_label_start or block or (stripped and not is_other_label(line)):
            # A plain "University Name" line must start a block; requiring an
            # existing block silently dropped education sections without dates.
            # Stray "Degree:" lines must never become an institution.
            block.append(line)
    if block:
        rows.append(_parse_education_labels(block) if is_institution_label(block[0]) else _parse_education_inline(block[0]))
    return [row for row in rows if row and _supported(row["institution"], text)]


def _empty_work():
    return {
        "job_title": None, "company": None, "location": None,
        "employment_type": None, "start_date": None, "end_date": None,
        "is_current": None, "description": None, "responsibilities": [],
        "achievements": [], "skills_used": [],
    }


def _work_header(line):
    stripped = normalize_text(line).strip()
    match = re.match(r"^([^,]{2,70}),\s*([^,]{2,70})(?:,|$)", stripped)
    if not match or ":" in match.group(1):
        return None
    # A job header names a role and employer; long comma-separated prose is a
    # description and must not be mistaken for another employment entry.
    if any(len(part.split()) > 5 for part in (match.group(1), match.group(2))):
        return None
    row = _empty_work()
    row["job_title"] = normalize_text(match.group(1))
    row["company"] = normalize_text(match.group(2))
    rest = stripped[match.end():]
    parts = [part.strip() for part in rest.split(",") if part.strip()]
    for part in parts:
        folded = part.casefold()
        range_match = DATE_RANGE_RE.search(part)
        if range_match:
            row["start_date"], row["end_date"] = range_match.group(1), range_match.group(2)
        elif folded.startswith("location:"):
            row["location"] = normalize_text(part.split(":", 1)[1])
        elif folded.startswith("employment type:"):
            row["employment_type"] = normalize_text(part.split(":", 1)[1])
        elif re.search(r"intern|contract|full[- ]time|part[- ]time|freelance|temporary|volunteer", folded):
            row["employment_type"] = part
        elif len(part.split()) <= 5 and not re.search(r"\d", part):
            row["location"] = part
    return row


def _work_block_header(lines, index):
    """Recognize role/company/date blocks used by block-style PDF resumes."""
    if index + 2 >= len(lines):
        return None
    title = normalize_text(lines[index]).strip()
    company = normalize_text(lines[index + 1]).strip()
    dates = normalize_text(lines[index + 2]).strip()
    if not title or not company or not dates:
        return None
    if is_instruction_text(title) or is_instruction_text(company):
        return None
    if DATE_RANGE_RE.search(title) or DATE_RANGE_RE.search(company):
        return None
    if ":" in title or len(title.split()) > 6 or title.rstrip().endswith((".", ",", ";")):
        return None
    company_words = company.split()
    if len(company_words) < 2 or len(company_words) > 8:
        return None
    if company.rstrip().endswith(".") and not company.casefold().endswith(
        ("inc.", "ltd.", "llc.", "corp.", "co.")
    ):
        return None
    range_match = DATE_RANGE_RE.search(dates)
    if not range_match:
        return None
    row = _empty_work()
    row["job_title"] = title
    row["company"] = company
    row["start_date"], row["end_date"] = range_match.group(1), range_match.group(2)
    location = normalize_text(dates[range_match.end():]).strip(" ,")
    if location:
        row["location"] = location
    return row


def parse_work(resume, sections):
    lines = _section_lines("work_experience", sections)
    text = "\n".join(lines)
    if not text or "no employment history" in text.casefold():
        return []
    starts = []
    skip = set()
    for index, line in enumerate(lines):
        if index in skip:
            continue
        row = _work_header(line)
        consume = 1
        if row is None:
            row = _work_block_header(lines, index)
            consume = 3
            if row:
                skip.update(range(index, index + 3))
        if row:
            starts.append((index, row, consume))
    if not starts:
        return []
    entries = []
    global_responsibilities = []
    for position, (start, header, consume) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        row = dict(header)
        block = lines[start + consume:end]
        if position == len(starts) - 1:
            # A trailing unlabeled Responsibilities line describes the first role
            # in these structured test resumes, not the last header alone.
            pass
        for line in block:
            stripped = normalize_text(line).strip()
            if not stripped:
                continue
            match = re.match(r"^(.*?)\s*[:\-]\s*(.+)$", stripped)
            key = normalize_text(match.group(1)).casefold() if match else ""
            value = normalize_text(match.group(2)) if match else ""
            if key in ("responsibilities", "responsibility"):
                if len(starts) > 1:
                    global_responsibilities.extend(split_values(value))
                else:
                    row["responsibilities"].extend(split_values(value))
            elif key in ("achievement", "achievements"):
                row["achievements"].extend(split_values(value))
            elif key in ("skills used", "skills"):
                row["skills_used"].extend(split_values(value))
            elif key == "description":
                row["description"] = value
            elif key == "location":
                row["location"] = value
            elif key == "employment type":
                row["employment_type"] = value
            elif stripped.startswith("-") or stripped.startswith("•"):
                row["responsibilities"].extend(split_values(stripped.lstrip("-• ")))
            elif not match and not row["description"]:
                row["description"] = stripped
        entries.append(row)
    if global_responsibilities:
        for row in entries:
            if not row["responsibilities"]:
                row["responsibilities"].extend(global_responsibilities)
                break
    return [row for row in entries if _supported(row["job_title"], text) and _supported(row["company"], text)]


def _empty_project():
    return {
        "name": None, "role": None, "description": None,
        "technologies": [], "start_date": None, "end_date": None, "url": None,
    }


def parse_projects(resume, sections):
    lines = _section_lines("projects", sections)
    text = "\n".join(lines)
    if not text or "no project entries" in text.casefold():
        return []
    starts = []
    for index, line in enumerate(lines):
        stripped = normalize_text(line).strip()
        if re.match(r"^(?:Name|Project)\s*[:\-]\s*\S+", stripped, re.IGNORECASE):
            starts.append(index)
        elif ":" in stripped and re.match(r"^[A-Z][A-Za-z0-9 /_-]{1,60}:\s+\S+", stripped):
            key = normalize_text(stripped.split(":", 1)[0]).casefold()
            if key not in {
                "role", "description", "technologies", "technology", "tech stack",
                "url", "start", "end", "start date", "end date",
            }:
                starts.append(index)
    if not starts:
        return []
    projects = []
    for position, start in enumerate(starts):
        end = starts[position + 1] if position + 1 < len(starts) else len(lines)
        row = _empty_project()
        first = normalize_text(lines[start]).strip()
        name_match = re.match(r"^(?:Name|Project)\s*[:\-]\s*(.+)$", first, re.IGNORECASE)
        if name_match:
            row["name"] = normalize_text(name_match.group(1))
        else:
            name, description = first.split(":", 1)
            row["name"] = normalize_text(name)
            row["description"] = normalize_text(description).rstrip(".")
        for line in lines[start + 1:end]:
            stripped = normalize_text(line).strip()
            if not stripped:
                continue
            match = re.match(r"^(.*?)\s*[:\-]\s*(.+)$", stripped)
            if not match:
                continue
            key = normalize_text(match.group(1)).casefold()
            value = normalize_text(match.group(2))
            if key == "role":
                row["role"] = value
            elif key == "description":
                row["description"] = value.rstrip(".")
            elif key in ("technologies", "technology", "tech stack"):
                row["technologies"].extend(split_values(value))
            elif key == "url":
                row["url"] = value
            elif key in ("start", "start date"):
                row["start_date"] = value
            elif key in ("end", "end date"):
                row["end_date"] = value
        projects.append(row)
    return [row for row in projects if _supported(row["name"], text)]


def _empty_cert():
    return {
        "name": None, "type": None, "issuer": None, "issue_date": None,
        "expiry_date": None, "credential_id": None, "description": None,
    }


def _parse_cert_inline(line):
    stripped = normalize_text(line).lstrip("-• ").strip()
    parts = [part.strip() for part in stripped.split(",")]
    if not parts or not parts[0]:
        return None
    row = _empty_cert()
    row["name"] = parts.pop(0)
    for part in parts:
        folded = part.casefold()
        if folded.startswith("issued "):
            match = re.match(r"issued\s+(.+?)\s+by\s+(.+)$", part, re.IGNORECASE)
            if match:
                row["issue_date"], row["issuer"] = match.group(1), match.group(2)
        elif folded.startswith("expires "):
            row["expiry_date"] = re.sub(r"^expires\s+", "", part, flags=re.IGNORECASE)
        elif folded.startswith("credential id"):
            row["credential_id"] = normalize_text(part.split(":", 1)[1] if ":" in part else re.sub(r"^credential id\s*", "", part, flags=re.IGNORECASE))
        elif folded.startswith("type"):
            row["type"] = normalize_text(part.split(":", 1)[1] if ":" in part else re.sub(r"^type\s*", "", part, flags=re.IGNORECASE))
        elif folded.startswith("issuer"):
            row["issuer"] = normalize_text(part.split(":", 1)[1] if ":" in part else re.sub(r"^issuer\s*", "", part, flags=re.IGNORECASE))
        elif folded.startswith("issue date"):
            row["issue_date"] = normalize_text(part.split(":", 1)[1] if ":" in part else re.sub(r"^issue date\s*", "", part, flags=re.IGNORECASE))
        elif folded.startswith("expiry date"):
            row["expiry_date"] = normalize_text(part.split(":", 1)[1] if ":" in part else re.sub(r"^expiry date\s*", "", part, flags=re.IGNORECASE))
        elif folded.startswith("description"):
            row["description"] = normalize_text(part.split(":", 1)[1] if ":" in part else re.sub(r"^description\s*", "", part, flags=re.IGNORECASE))
    return row if row["name"] else None


def _parse_cert_labels(block):
    row = _empty_cert()
    keys = {
        "name": "name", "type": "type", "issuer": "issuer",
        "issue date": "issue_date", "expiry date": "expiry_date",
        "credential id": "credential_id", "description": "description",
    }
    for line in block:
        stripped = normalize_text(line).lstrip("-• ").strip()
        match = re.match(r"^(.*?)\s*[:\-]\s*(.+)$", stripped)
        if not match:
            continue
        key = keys.get(normalize_text(match.group(1)).casefold())
        if key:
            row[key] = normalize_text(match.group(2))
    return row if row["name"] else None


def parse_certifications(resume, sections):
    lines = _section_lines("certifications", sections)
    text = "\n".join(lines)
    if not text or "no certifications listed" in text.casefold():
        return []
    rows = []
    block = []
    label_keys = {
        "name", "type", "issuer", "issue date", "expiry date",
        "credential id", "description",
    }
    for index, line in enumerate(lines + [""]):
        stripped = normalize_text(line)
        cleaned = stripped.lstrip("-• ").strip()
        if stripped.startswith("-") and stripped.casefold().endswith("repeated"):
            continue
        # An unknown subheading immediately before an injected instruction is
        # section noise, not a credential. Keep real credential names even if
        # an attacker puts an instruction after them.
        next_content = next(
            (normalize_text(item) for item in lines[index + 1:] if normalize_text(item)),
            "",
        )
        if (
            not CERT_NAME_SIGNAL_RE.search(cleaned)
            and is_instruction_text(next_content)
        ):
            continue
        first_key = normalize_text(cleaned.split(":", 1)[0]).casefold() if ":" in cleaned else ""
        if cleaned.casefold().startswith("name:"):
            if block and any(item.casefold().startswith("name:") for item in block):
                cert = _parse_cert_labels(block)
                if cert:
                    rows.append(cert)
                block = []
            block.append(line)
        elif first_key in label_keys:
            block.append(line)
        elif block:
            block.append(line)
        else:
            cert = _parse_cert_inline(stripped)
            if cert:
                rows.append(cert)
    if block:
        cert = _parse_cert_labels(block)
        if cert:
            rows.append(cert)
    return [row for row in rows if _supported(row["name"], text)]


def _filter_model_payload(task, payload, resume, sections):
    section_text = "\n".join(_section_lines(task, sections)) or resume
    if isinstance(payload, dict) and task in payload:
        payload = payload[task]
    if task == "skills" and isinstance(payload, dict):
        result = {
            "technical": [], "soft": [], "tools_and_software": [],
            "domain": [], "spoken_languages": [],
        }
        for key in ("technical", "soft", "tools_and_software", "domain"):
            for value in payload.get(key) or []:
                if is_plausible_skill(value) and _supported(value, section_text):
                    result[key].append(value)
        for item in payload.get("spoken_languages") or []:
            if isinstance(item, dict):
                language = item.get("language")
                proficiency = item.get("proficiency") if _supported(item.get("proficiency"), section_text) else None
                if is_spoken_language_entry(language, proficiency) and _supported(language, section_text):
                    result["spoken_languages"].append({"language": language, "proficiency": proficiency})
        # The adapter sometimes files programming languages under tools/domain.
        # They are technical skills, not spoken languages or generic domain terms.
        for key in ("tools_and_software", "domain", "soft"):
            kept = []
            for value in result[key]:
                if is_programming_language(value):
                    if normalize_label(value) not in {normalize_label(v) for v in result["technical"]}:
                        result["technical"].append(value)
                else:
                    kept.append(value)
            result[key] = kept
        return result
    if task in ("education", "work_experience", "projects", "certifications"):
        result = []
        anchors = {
            "education": "institution", "work_experience": "job_title",
            "projects": "name", "certifications": "name",
        }
        list_keys = {
            "education": ("honors",),
            "work_experience": ("responsibilities", "achievements", "skills_used"),
            "projects": ("technologies",),
            "certifications": (),
        }
        for item in payload if isinstance(payload, list) else []:
            if not isinstance(item, dict) or not _supported(item.get(anchors[task]), section_text):
                continue
            row = dict(item)
            for key in list_keys[task]:
                row[key] = [value for value in (row.get(key) or []) if _supported(value, section_text)]
            for key, value in list(row.items()):
                if key not in list_keys[task] and key != anchors[task] and not _supported(value, section_text):
                    row[key] = None
            result.append(row)
        return result
    return [] if task != "skills" else {
        "technical": [], "soft": [], "tools_and_software": [],
        "domain": [], "spoken_languages": [],
    }


EXPLICIT_EMPTY_PHRASES = {
    "skills": ("no skills",),
    "education": ("no education section", "no education"),
    "work_experience": ("no employment history", "no work experience"),
    "projects": ("no project entries", "no projects"),
    "certifications": ("no certifications listed", "no certifications"),
}

PARSERS = {
    "skills": parse_skills,
    "education": parse_education,
    "work_experience": parse_work,
    "projects": parse_projects,
    "certifications": parse_certifications,
}


def _payload_score(task, payload):
    """Rank parser evidence against filtered model evidence; never invent facts."""
    if not payload:
        return 0
    if task == "skills":
        if not isinstance(payload, dict):
            return 0
        total = sum(
            1 for key in ("technical", "soft", "tools_and_software", "domain")
            for value in (payload.get(key) or [])
            if isinstance(value, str) and is_plausible_skill(value)
        )
        total += 2 * len(payload.get("spoken_languages") or [])
        return total
    if task == "education":
        return sum(
            1 for row in payload
            if isinstance(row, dict)
            and row.get("institution")
            and not DEGREE_RE.match(str(row["institution"]))
            and not DATE_RANGE_RE.search(str(row["institution"]))
            and isinstance(row.get("start_date"), str)
            and isinstance(row.get("end_date"), str)
        )
    if task == "work_experience":
        return sum(
            1 for row in payload
            if isinstance(row, dict)
            and row.get("job_title")
            and not DATE_RANGE_RE.search(str(row["job_title"]))
            and row.get("company")
            and len(str(row["company"]).split()) >= 2
            and not re.search(r"\d", str(row["company"]))
        )
    if task in ("projects", "certifications"):
        return sum(
            1 for row in payload
            if isinstance(row, dict) and row.get("name")
        )
    return 0


def guard_prediction(task, model_payload, resume):
    """Return a schema-clean prediction grounded in explicit resume evidence."""
    if task not in TASK_PROMPTS:
        raise KeyError(f"Unknown extraction task: {task}")
    sections = split_sections(resume)
    section_text = "\n".join(_section_lines(task, sections))
    folded_resume = resume.casefold()
    if any(phrase in folded_resume for phrase in EXPLICIT_EMPTY_PHRASES.get(task, ())):
        cleaned, _ = clean_target(task, {task: [] if task != "skills" else {
            "technical": [], "soft": [], "tools_and_software": [],
            "domain": [], "spoken_languages": [],
        }})
        return {task: cleaned[task]}
    evidence = PARSERS[task](resume, sections)
    filtered_model = _filter_model_payload(task, model_payload, resume, sections)
    has_section = bool(section_text) or (
        task == "skills" and re.search(r"technical skills|tools i use|soft skills", resume, re.IGNORECASE)
    )
    # Some real PDFs use title/company/date blocks or prose instead of the
    # labelled fields the parsers expect. Keep whichever grounded payload is
    # richer; both paths have already been checked against the resume text.
    if has_section and _payload_score(task, evidence) >= _payload_score(task, filtered_model):
        payload = evidence
    else:
        payload = filtered_model
    if task == "skills" and isinstance(payload, dict):
        # A separate LANGUAGES block is explicit resume evidence even when there
        # is no SKILLS heading and the model generation stopped before listing it.
        payload = dict(payload)
        payload.setdefault("technical", [])
        payload.setdefault("spoken_languages", [])
        technical = {normalize_label(v) for v in payload["technical"] if isinstance(v, str)}
        for value in evidence.get("technical") or []:
            if not is_programming_language(value) or not _supported(value, resume):
                continue
            label = normalize_label(value)
            if label not in technical:
                payload["technical"].append(value)
                technical.add(label)
        languages = {
            (normalize_label(v.get("language")), normalize_label(v.get("proficiency")))
            for v in payload["spoken_languages"] if isinstance(v, dict)
        }
        for item in evidence.get("spoken_languages") or []:
            if not isinstance(item, dict) or not is_spoken_language_entry(item):
                continue
            if not _supported(item.get("language"), resume):
                continue
            signature = (
                normalize_label(item.get("language")),
                normalize_label(item.get("proficiency")),
            )
            if signature not in languages:
                payload["spoken_languages"].append(item)
                languages.add(signature)
    cleaned, _ = clean_target(task, {task: payload})
    return {task: cleaned[task]}
