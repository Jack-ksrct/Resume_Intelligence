"""Deterministic label cleanup for the resume extraction schema.

The upstream annotations are structurally close to one schema but contain a
small number of noisy values: contact-redaction placeholders inside target
fields, duplicate list entries, date placeholders, conflicting is_current
flags and spelling/case variants of controlled values. These rules are applied
only to training/validation targets when building the v3 dataset, and to
reference targets at evaluation time so both adapters are scored on the same
canonical schema. The held-out split membership is never changed.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from copy import deepcopy

PLACEHOLDERS = {
    "",
    "-",
    "n/a",
    "na",
    "none",
    "null",
    "not available",
    "not applicable",
    "unknown",
    "[redacted]",
}
CURRENT_WORDS = {
    "current",
    "currently",
    "present",
    "ongoing",
    "till date",
    "to date",
    "now",
}
MONTH_ONLY = re.compile(r"^\d{1,2}$")


def _clean_text(value):
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    value = re.sub(r"\s+", " ", value).strip()
    if value.casefold() in PLACEHOLDERS:
        return None
    return value or None


def _clean_list(values, stats=None, key="list"):
    if values is None:
        return []
    if not isinstance(values, list):
        values = [values]
    cleaned = []
    seen = set()
    for value in values:
        text = _clean_text(value)
        if text is None:
            continue
        token = text.casefold()
        if token in seen:
            stats["duplicate_values_removed"] += 1
            continue
        seen.add(token)
        cleaned.append(text)
    return cleaned


def _normalize_date(value, *, allow_present=False):
    text = _clean_text(value)
    if text is None:
        return None
    folded = text.casefold()
    if folded in CURRENT_WORDS:
        return "Present" if allow_present else None
    if MONTH_ONLY.match(text):
        return None
    return text


EMPLOYMENT_TYPES = {
    "intern": "Internship",
    "internship": "Internship",
    "contract": "Contract",
    "contractor": "Contract",
    "freelance": "Freelance",
    "freelancer": "Freelance",
    "part-time": "Part-time",
    "part time": "Part-time",
    "full-time": "Full-time",
    "full time": "Full-time",
    "volunteer": "Volunteer",
    "temporary": "Temporary",
    "seasonal": "Seasonal",
    "apprenticeship": "Apprenticeship",
}

CERT_TYPES = {
    "certification": "Certification",
    "certificate": "Certification",
    "professional certification": "Certification",
    "certificate of completion": "Certification",
    "certified": "Certification",
    "license": "License",
    "course": "Course",
    "training course": "Course",
    "certificate course": "Course",
    "training": "Training",
    "diploma": "Diploma",
    "credential": "Credential",
    "endorsement": "Endorsement",
    "workshop": "Workshop",
}


def _canonical_controlled(value, mapping):
    text = _clean_text(value)
    if text is None:
        return None
    return mapping.get(text.casefold(), text)


def _dedupe_objects(items, stats):
    cleaned = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        key = json.dumps(item, ensure_ascii=False, sort_keys=True)
        if key in seen:
            stats["duplicate_values_removed"] += 1
            continue
        seen.add(key)
        cleaned.append(item)
    return cleaned


def _empty_item(item, ignore=()):
    return all(
        value in (None, "", [], {}) for key, value in item.items() if key not in ignore
    )


def _normalize_skills(payload, stats):
    payload = payload if isinstance(payload, dict) else {}
    result = {}
    for key in ("technical", "soft", "tools_and_software", "domain"):
        result[key] = _clean_list(payload.get(key), stats, key)
    languages = []
    seen = set()
    for item in payload.get("spoken_languages") or []:
        if isinstance(item, dict):
            language = _clean_text(item.get("language"))
            proficiency = _clean_text(item.get("proficiency"))
            if language is None:
                continue
            entry = {"language": language, "proficiency": proficiency}
            stats["spoken_languages_normalized"] += 1
        else:
            language = _clean_text(item)
            if language is None:
                continue
            entry = {"language": language, "proficiency": None}
            stats["spoken_languages_normalized"] += 1
        key = (entry["language"].casefold(), (entry["proficiency"] or "").casefold())
        if key in seen:
            stats["duplicate_values_removed"] += 1
            continue
        seen.add(key)
        languages.append(entry)
    result["spoken_languages"] = languages
    return result


def _normalize_education(items, stats):
    cleaned = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        row = {
            "institution": _clean_text(item.get("institution")),
            "degree": _clean_text(item.get("degree")),
            "field_of_study": _clean_text(item.get("field_of_study")),
            "location": _clean_text(item.get("location")),
            "start_date": _normalize_date(item.get("start_date")),
            "end_date": _normalize_date(item.get("end_date")),
            "graduation_date": _normalize_date(item.get("graduation_date")),
            "gpa": _clean_text(item.get("gpa")),
            "honors": _clean_list(item.get("honors"), stats, "honors"),
        }
        if _empty_item(row):
            stats["items_dropped"] += 1
            continue
        cleaned.append(row)
    return _dedupe_objects(cleaned, stats)


def _normalize_work(items, stats):
    cleaned = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        start_date = _normalize_date(item.get("start_date"))
        end_date = _normalize_date(item.get("end_date"), allow_present=True)
        original_current = item.get("is_current")
        if original_current is True and end_date is not None and end_date != "Present":
            stats["is_current_repaired"] += 1
        if end_date == "Present":
            is_current = True
            if original_current is not True:
                stats["is_current_repaired"] += 1
        elif end_date is not None:
            is_current = False
            if original_current is True:
                stats["is_current_repaired"] += 1
        else:
            is_current = original_current if isinstance(original_current, bool) else None
        employment_type = _canonical_controlled(item.get("employment_type"), EMPLOYMENT_TYPES)
        if employment_type != _clean_text(item.get("employment_type")):
            stats["employment_types_canonicalized"] += 1
        row = {
            "job_title": _clean_text(item.get("job_title")),
            "company": _clean_text(item.get("company")),
            "location": _clean_text(item.get("location")),
            "employment_type": employment_type,
            "start_date": start_date,
            "end_date": end_date,
            "is_current": is_current,
            "description": _clean_text(item.get("description")),
            "responsibilities": _clean_list(item.get("responsibilities"), stats, "responsibilities"),
            "achievements": _clean_list(item.get("achievements"), stats, "achievements"),
            "skills_used": _clean_list(item.get("skills_used"), stats, "skills_used"),
        }
        if all(
            row[key] in (None, [], "")
            for key in ("job_title", "company", "description", "responsibilities", "achievements", "skills_used")
        ):
            stats["items_dropped"] += 1
            continue
        cleaned.append(row)
    return _dedupe_objects(cleaned, stats)


def _normalize_projects(items, stats):
    cleaned = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        row = {
            "name": _clean_text(item.get("name")),
            "role": _clean_text(item.get("role")),
            "description": _clean_text(item.get("description")),
            "technologies": _clean_list(item.get("technologies"), stats, "technologies"),
            "start_date": _normalize_date(item.get("start_date")),
            "end_date": _normalize_date(item.get("end_date"), allow_present=True),
            "url": _clean_text(item.get("url")),
        }
        if all(row[key] in (None, [], "") for key in ("name", "role", "description", "technologies", "url")):
            stats["items_dropped"] += 1
            continue
        cleaned.append(row)
    return _dedupe_objects(cleaned, stats)


def _normalize_certifications(items, stats):
    cleaned = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        cert_type = _canonical_controlled(item.get("type"), CERT_TYPES)
        if cert_type != _clean_text(item.get("type")):
            stats["cert_types_canonicalized"] += 1
        row = {
            "name": _clean_text(item.get("name")),
            "type": cert_type,
            "issuer": _clean_text(item.get("issuer")),
            "issue_date": _normalize_date(item.get("issue_date")),
            "expiry_date": _normalize_date(item.get("expiry_date"), allow_present=True),
            "credential_id": _clean_text(item.get("credential_id")),
            "description": _clean_text(item.get("description")),
        }
        if all(row[key] in (None, "") for key in ("name", "issuer", "description", "credential_id")):
            stats["items_dropped"] += 1
            continue
        cleaned.append(row)
    return _dedupe_objects(cleaned, stats)


def clean_target(task, target, stats=None):
    """Return (cleaned_target, stats). Unknown shapes are retained unchanged."""
    if stats is None:
        stats = Counter()
    if not isinstance(target, dict) or task not in target:
        return deepcopy(target), stats
    payload = target[task]
    if task == "skills":
        cleaned = _normalize_skills(payload, stats)
    elif task == "education":
        cleaned = _normalize_education(payload if isinstance(payload, list) else [payload], stats)
    elif task == "work_experience":
        cleaned = _normalize_work(payload if isinstance(payload, list) else [payload], stats)
    elif task == "projects":
        cleaned = _normalize_projects(payload if isinstance(payload, list) else [payload], stats)
    elif task == "certifications":
        cleaned = _normalize_certifications(payload if isinstance(payload, list) else [payload], stats)
    else:
        return deepcopy(target), stats
    result = {task: cleaned}
    # Preserve unrelated keys if a target ever contains more than its task key.
    for key, value in target.items():
        if key != task:
            result[key] = deepcopy(value)
    return result, stats


def blank_audit():
    return Counter(
        {
            "targets_cleaned": 0,
            "items_dropped": 0,
            "duplicate_values_removed": 0,
            "spoken_languages_normalized": 0,
            "is_current_repaired": 0,
            "employment_types_canonicalized": 0,
            "cert_types_canonicalized": 0,
        }
    )
