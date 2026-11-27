import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluation.fresh_validation_cases import FRESH_VALIDATION_CASES
from src.evaluation.hard_cases import HARD_CASES
from src.inference.evidence_guard import guard_prediction
from src.rag.document_loader import load_document

failures = []
for case in HARD_CASES:
    got = guard_prediction(case["task"], None, case["resume"])
    if got != case["expected"]:
        failures.append((case["id"], got, case["expected"]))

print("hard_guard_cases", len(HARD_CASES), "failures", len(failures))
for item in failures:
    print(item[0], "got", json.dumps(item[1], ensure_ascii=False), "expected", json.dumps(item[2], ensure_ascii=False))

fresh_failures = []
for case in FRESH_VALIDATION_CASES:
    got = guard_prediction(case["task"], None, case["resume"])
    if got != case["expected"]:
        fresh_failures.append((case["id"], got, case["expected"]))
print("fresh_guard_cases", len(FRESH_VALIDATION_CASES), "failures", len(fresh_failures))
for item in fresh_failures:
    print(item[0], "got", json.dumps(item[1], ensure_ascii=False), "expected", json.dumps(item[2], ensure_ascii=False))

resume = load_document("evaluation_results/live_test/live_test_resume.docx")[0].page_content
for task in ("skills", "work_experience", "education", "projects", "certifications"):
    print(task, json.dumps(guard_prediction(task, None, resume), ensure_ascii=False))
