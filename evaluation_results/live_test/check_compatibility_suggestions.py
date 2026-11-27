import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.matching.job_matcher import build_improvement_suggestions, match
from src.rag.document_loader import load_document

resume = load_document("evaluation_results/live_test/live_test_resume.docx")[0].page_content
job = "Backend engineer using Python, FastAPI, SQL and Docker. Nice to have Rust and Kubernetes."
result = match(resume, job)
assert result["percentage"] < 90, result["percentage"]
assert result["improvement"]["triggered"]
suggestion_text = " ".join(result["improvement"]["items"])
assert "rust" in suggestion_text.casefold()
assert "kubernetes" in suggestion_text.casefold()
assert "python" in suggestion_text.casefold()
assert "learning goal" in suggestion_text.casefold()

high = build_improvement_suggestions({"percentage": 95.0, "matched": [], "missing": []})
assert high["triggered"] is False and high["items"] == []

empty = build_improvement_suggestions({"percentage": 0.0, "matched": [], "missing": []})
assert empty["triggered"] and "Review the role brief manually" in empty["items"][0]

print("percentage", result["percentage"])
print("improvement", json.dumps(result["improvement"], ensure_ascii=False))
print("checks", "passed")
