"""Regressions for the four live-app extraction quality findings."""
import unittest
from unittest.mock import patch

from src.inference import profile_analysis
from src.inference.evidence_guard import guard_prediction, recover_json_object
from src.matching.job_matcher import (
    build_evidence_summary,
    build_improvement_suggestions,
    match,
)
from src.preprocessing.skill_validation import is_plausible_skill
from src.rag.answer_guard import NOT_FOUND_MESSAGE, guard_answer
from src.rag.document_loader import normalize_pdf_text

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

    def test_action_phrases_are_not_skills(self):
        for value in (
            "fostering collaboration",
            "enhancing process efficiency by 30%",
            "Led a team to design",
        ):
            self.assertFalse(is_plausible_skill(value), value)


class BlockResumeGuardTests(unittest.TestCase):
    resume = """SUMMARY
Data Analyst with SQL, Python and GitHub.
EXPERIENCE
Data Analyst
TechSphere Solutions
Jun 2021 - Feb 2023 San Antonio, TX
IoT Device Data Streamlining
Developed an open-source tool.
EDUCATION
Bachelor of Science in Computer Science
University of Texas at Austin
Jan 2018 - Jan 2021 Austin, TX
LANGUAGES
English
Native
"""

    def test_block_style_education_uses_supported_model_evidence(self):
        payload = {"education": [{
            "institution": "University of Texas at Austin",
            "degree": "Bachelor of Science", "field_of_study": "Computer Science",
            "location": "Austin, TX", "start_date": "Jan 2018", "end_date": "Jan 2021",
        }]}
        row = guard_prediction("education", payload, self.resume)["education"][0]
        self.assertEqual(row["institution"], "University of Texas at Austin")
        self.assertEqual(row["field_of_study"], "Computer Science")
        self.assertEqual(row["start_date"], "Jan 2018")

    def test_block_style_work_uses_supported_model_evidence(self):
        payload = {"work_experience": [{
            "job_title": "Data Analyst", "company": "TechSphere Solutions",
            "location": "San Antonio, TX", "start_date": "Jun 2021", "end_date": "Feb 2023",
        }]}
        row = guard_prediction("work_experience", payload, self.resume)["work_experience"][0]
        self.assertEqual(row["job_title"], "Data Analyst")
        self.assertEqual(row["company"], "TechSphere Solutions")

    def test_block_style_work_headers_are_parsed_without_date_as_title(self):
        resume = """EXPERIENCE
Senior Data Analyst
Insightful Analytics Inc.
Mar 2023 - Present  Austin, TX
Led a team to design dashboards reducing report generation time by 40%.
Data Analyst
TechSphere Solutions
Jun 2021 - Feb 2023  San Antonio, TX
Developed data visualizations that enhanced client engagement by 35%.
LANGUAGES
English
Native
"""
        rows = guard_prediction("work_experience", {}, resume)["work_experience"]
        self.assertEqual(
            [row["job_title"] for row in rows],
            ["Senior Data Analyst", "Data Analyst"],
        )
        self.assertEqual(rows[0]["company"], "Insightful Analytics Inc.")
        self.assertEqual(rows[0]["start_date"], "Mar 2023")
        self.assertIn("40%", rows[0]["description"])

    def test_separate_languages_block_survives_truncated_skills_output(self):
        resume = """SUMMARY
Data Analyst with SQL and Python.
LANGUAGES
English
Native
Spanish
Advanced
"""
        skills = guard_prediction("skills", {}, resume)["skills"]
        self.assertEqual(
            skills["spoken_languages"],
            [
                {"language": "English", "proficiency": "Native"},
                {"language": "Spanish", "proficiency": "Advanced"},
            ],
        )

    def test_programming_languages_file_under_tools_move_to_technical(self):
        payload = {"skills": {
            "technical": [], "soft": [], "tools_and_software": ["SQL", "Python", "GitHub"],
            "domain": [], "spoken_languages": [],
        }}
        skills = guard_prediction("skills", payload, self.resume)["skills"]
        self.assertEqual(skills["technical"], ["SQL", "Python"])
        self.assertEqual(skills["tools_and_software"], ["GitHub"])


class PdfNormalizationTests(unittest.TestCase):
    def test_bullets_footer_and_nbsp_are_normalized(self):
        raw = (
            "Experience\nData Analyst\xa0TechSphere\n"
            "\ufffdLed a team.\ufffdRefined data.\nwww.enhancv.com Powered by"
        )
        out = normalize_pdf_text(raw)
        self.assertIn("Data Analyst TechSphere", out)
        self.assertIn("\nLed a team.\nRefined data.", out)
        self.assertNotIn("Powered by", out)
        self.assertNotIn("\ufffd", out)

    def test_visual_wraps_are_rejoined_without_merging_labels(self):
        raw = """SUMMARY
Bringing 5 years of robust experience in data analysis with expertise in
SQL and Python, delivering actionable insights.
EXPERIENCE
Senior Data Analyst
Insightful Analytics Inc.
Led a team to design dashboards reducing report
generation time by 40%.
PROJECTS
IoT Device Data Streamlining
Developed an open-source tool. GitHub:
github.com/jamesjones/iotdata
"""
        out = normalize_pdf_text(raw)
        self.assertIn("SUMMARY\nBringing 5 years", out)
        self.assertIn("expertise in SQL and Python", out)
        self.assertIn("Senior Data Analyst\nInsightful Analytics Inc.", out)
        self.assertIn("reducing report generation time by 40%.", out)
        self.assertIn("GitHub: github.com/jamesjones/iotdata", out)


class TruncatedJsonTests(unittest.TestCase):
    truncated = (
        '{"skills": {"technical": [], "soft": [], '
        '"tools_and_software": ["SQL", "Python", "Git'
    )

    def test_truncated_generation_is_repaired_without_new_values(self):
        self.assertEqual(
            recover_json_object(self.truncated),
            {
                "skills": {
                    "technical": [],
                    "soft": [],
                    "tools_and_software": ["SQL", "Python"],
                }
            },
        )

    def test_guard_keeps_supported_skills_from_repaired_payload(self):
        resume = "SUMMARY\nData Analyst with SQL and Python.\n"
        skills = guard_prediction("skills", recover_json_object(self.truncated), resume)["skills"]
        self.assertEqual(skills["technical"], ["SQL", "Python"])

    def test_recovered_payload_is_not_reported_as_parse_failure(self):
        resume = "SUMMARY\nData Analyst with SQL and Python.\n"
        with patch.object(profile_analysis, "generate", return_value=self.truncated):
            profile, errors = profile_analysis.analyze_resume(resume, object(), None)
        self.assertEqual(errors, [])
        self.assertEqual(profile["skills"]["technical"], ["SQL", "Python"])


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

    def test_matching_role_title_is_acknowledged_without_changing_score(self):
        result = match(
            "Senior Data Analyst\nSQL Python",
            "i am looking for data analyst role in microsoft",
        )
        self.assertEqual(result["denominator"], 0)
        self.assertEqual(result["percentage"], 0)
        self.assertIn("data analyst", result["role_overlap"])
        notice = result["improvement"]["notice"]
        self.assertIn("already lists", notice)
        self.assertIn("skill terms, not job titles", notice)

    def test_evidence_summary_does_not_invent_job_responsibilities(self):
        resume = "SUMMARY\nData Analyst with SQL and Python.\n"
        job = "i am looking for data analyst role in microsoft"
        result = match(resume, job)
        summary = build_evidence_summary(result, resume, job)
        self.assertNotIn("Azure", summary)
        self.assertNotIn("Power BI", summary)
        self.assertNotIn("predictive", summary)
        self.assertIn("data analyst", summary)
        self.assertIn("Data Analyst with SQL and Python.", summary)

    def test_evidence_summary_reports_only_detected_job_terms(self):
        resume = "SUMMARY\nData Analyst with SQL and Python.\n"
        job = "Need SQL, Power BI and Azure for reporting."
        result = match(resume, job)
        summary = build_evidence_summary(result, resume, job)
        folded_summary = summary.casefold()
        self.assertIn("sql", folded_summary)
        self.assertIn("power bi", folded_summary)
        self.assertIn("azure", folded_summary)
        self.assertNotIn("predictive", summary)


if __name__ == "__main__":
    unittest.main()
