"""Regressions for the four live-app extraction quality findings."""
import unittest

from src.inference.evidence_guard import guard_prediction
from src.matching.job_matcher import build_improvement_suggestions, match
from src.rag.answer_guard import NOT_FOUND_MESSAGE, guard_answer

BLOB = (
    "K.S. Rangasamy College of Technology - TiruchengodeIndiaIsha Vidhya Matric "
    "Hr. Sec School - ErodePerformed data cleaningpreprocessingand analysis using "
    "PythonPandas Supervised & Unsupervised Learning Federated Learning Model"
)
NO_HEADING_RESUME = f"""PROFILE
Jack Christopher A
{BLOB}
Programming: Python, C, Java
"""


class SkillGuardTests(unittest.TestCase):
    def test_education_blob_and_programming_languages_are_not_extracted(self):
        payload = {"skills": {
            "technical": [BLOB, "Python"], "soft": [], "tools_and_software": [],
            "domain": [], "spoken_languages": [
                {"language": "Python"}, {"language": "C"}, {"language": "Java"},
            ],
        }}
        result = guard_prediction("skills", payload, NO_HEADING_RESUME)["skills"]
        self.assertEqual(result["technical"], ["Python"])
        self.assertEqual(result["spoken_languages"], [])

    def test_languages_heading_routes_code_names_to_technical(self):
        resume = """PROFILE
Jack Christopher A

SKILLS
Languages: Python, C, Java
Spoken languages: Tamil (native), English (B2)
"""
        result = guard_prediction("skills", {}, resume)["skills"]
        self.assertEqual(result["technical"], ["Python", "C", "Java"])
        self.assertEqual(
            result["spoken_languages"],
            [
                {"language": "Tamil", "proficiency": "native"},
                {"language": "English", "proficiency": "B2"},
            ],
        )


class AnswerGuardTests(unittest.TestCase):
    def test_refusal_is_replaced_with_matching_resume_sentences(self):
        passages = [
            "Built a reporting service using Java and Spring Boot.",
            "Project Atlas covered attendance tracking.",
        ]
        answer = guard_answer("Not found.", "Which projects mention Java?", passages)
        self.assertTrue(answer.startswith("From your resume:"))
        self.assertIn("Java", answer)
        self.assertNotIn("attendance", answer)

    def test_refusal_without_evidence_stays_not_found(self):
        self.assertEqual(
            guard_answer("Not found", "Which projects mention Java?", ["No details"]),
            NOT_FOUND_MESSAGE,
        )

    def test_supported_answer_is_unchanged(self):
        self.assertEqual(
            guard_answer("Java appears in the reporting service.", "Java?", ["Java"]),
            "Java appears in the reporting service.",
        )

    def test_degenerate_refusal_is_replaced_with_matching_resume_sentences(self):
        passages = [
            "Java Mini Project — Student Database Management System",
            "Skilled in Python, Java, and ML fundamentals",
        ]
        answer = guard_answer(
            "Found not used.", "is there any project done in java?", passages
        )
        self.assertTrue(answer.startswith("From your resume:"))
        self.assertIn("Java Mini Project", answer)

    def test_unsupported_short_answer_falls_back_to_evidence(self):
        passages = ["Built a Java Spring Boot service for student records."]
        answer = guard_answer("Yes.", "Any Java work?", passages)
        self.assertTrue(answer.startswith("From your resume:"))
        self.assertIn("Java", answer)


class SuggestionTests(unittest.TestCase):
    def test_empty_job_skill_set_shows_notice_not_empty_panel(self):
        result = match("Python SQL", "We value thoughtful engineers.")
        self.assertEqual(result["denominator"], 0)
        improvement = build_improvement_suggestions(result)
        self.assertFalse(improvement["triggered"])
        self.assertEqual(improvement["items"], [])
        self.assertIn("No recognizable skill terms", improvement["notice"])

    def test_real_gap_always_produces_items(self):
        result = match("Python SQL", "Python Docker Kubernetes")
        improvement = build_improvement_suggestions(result)
        self.assertTrue(improvement["triggered"])
        self.assertTrue(improvement["items"])
        self.assertIn("docker", " ".join(improvement["items"]).casefold())


if __name__ == "__main__":
    unittest.main()
