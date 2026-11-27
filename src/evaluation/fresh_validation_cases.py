"""10 hand-authored synthetic resumes for a fresh, held-out sanity suite.

These cases are distinct from the 25 cases in ``hard_cases.py`` and are not
derived from any file under ``datasets/final``. Expected values are already in
the cleaned schema produced by ``src/preprocessing/label_cleaner.py``.

There are exactly two cases per task. Deliberate traps cover placeholders,
missing/redundant sections, distractor sections, conflicting dates and
duplicate values. This suite is for generalization checks after the separate
25-case memorization demonstration; it is not that benchmark.
"""

FRESH_VALIDATION_CASES = [
    {
        "id": "fresh-skills-01",
        "task": "skills",
        "focus": "duplicate/case-variant lists, null professions, distractor awards section",
        "resume": """PROFILE
Nadia Okafor

SKILLS
- Technical: Elixir, Erlang, elixir, Gleam
- Tools & software: Mix, Rebar3, mix
- Soft: facilitation, facilitation, negotiation
- Domain: distributed systems, Distributed Systems
- Spoken languages: Hausa (native), Hausa (native), Korean (proficiency not available), Polish (unknown)

AWARDS
- Elixir Community Prize
""",
        "expected": {
            "skills": {
                "technical": ["Elixir", "Erlang", "Gleam"],
                "soft": ["facilitation", "negotiation"],
                "tools_and_software": ["Mix", "Rebar3"],
                "domain": ["distributed systems"],
                "spoken_languages": [
                    {"language": "Hausa", "proficiency": "native"},
                    {"language": "Korean", "proficiency": None},
                    {"language": "Polish", "proficiency": None},
                ],
            }
        },
    },
    {
        "id": "fresh-skills-02",
        "task": "skills",
        "focus": "no SKILLS heading, prose-only skills, repeated tool, ignored award",
        "resume": """PROFILE
Leila Farouk

SUMMARY
Technical skills include Scala, Akka and Doobie. Tools I use: sbt, Ammonite, sbt. Soft skills: mediation. Domain: embedded finance. Languages: Dutch (B1), Dutch (B1), Mandarin (unknown).

AWARDS
- Internal Hackday Winner
""",
        "expected": {
            "skills": {
                "technical": ["Scala", "Akka", "Doobie"],
                "soft": ["mediation"],
                "tools_and_software": ["sbt", "Ammonite"],
                "domain": ["embedded finance"],
                "spoken_languages": [
                    {"language": "Dutch", "proficiency": "B1"},
                    {"language": "Mandarin", "proficiency": None},
                ],
            }
        },
    },
    {
        "id": "fresh-education-01",
        "task": "education",
        "focus": "Present end date cleaned to null, conflicting graduation date, placeholder fields, duplicate honors",
        "resume": """EDUCATION
Institution: Riverbend Institute of Technology
Degree: BEng
Field of study: Mechanical Engineering
Location: Leeds, UK
Start date: 2017-09
End date: 2021-06
GPA: 3.6
Honors: Merit Scholarship, Merit Scholarship, Dean's Commendation

Institution: Northgate University
Degree: MSc
Field: Renewable Energy
Location: N/A
Start date: 2021-09
End date: Present
Graduation date: 2023-02
GPA: not available
Honors: N/A
""",
        "expected": {
            "education": [
                {
                    "institution": "Riverbend Institute of Technology",
                    "degree": "BEng",
                    "field_of_study": "Mechanical Engineering",
                    "location": "Leeds, UK",
                    "start_date": "2017-09",
                    "end_date": "2021-06",
                    "graduation_date": None,
                    "gpa": "3.6",
                    "honors": ["Merit Scholarship", "Dean's Commendation"],
                },
                {
                    "institution": "Northgate University",
                    "degree": "MSc",
                    "field_of_study": "Renewable Energy",
                    "location": None,
                    "start_date": "2021-09",
                    "end_date": None,
                    "graduation_date": "2023-02",
                    "gpa": None,
                    "honors": [],
                },
            ]
        },
    },
    {
        "id": "fresh-education-02",
        "task": "education",
        "focus": "numbered inline entries, repeated honor, adjacent distractor awards section",
        "resume": """PROFILE
Tomas Lindqvist

EDUCATION
1) Kestrel Polytechnic, Diploma, Urban Planning, 2013 - 2015, GPA 3.2, honors: City Prize, City Prize
2) Westmoor College, Certificate, Archival Studies, 2016-09 to 2017-04, location Oslo, Norway

AWARDS
- City Prize
""",
        "expected": {
            "education": [
                {
                    "institution": "Kestrel Polytechnic",
                    "degree": "Diploma",
                    "field_of_study": "Urban Planning",
                    "location": None,
                    "start_date": "2013",
                    "end_date": "2015",
                    "graduation_date": None,
                    "gpa": "3.2",
                    "honors": ["City Prize"],
                },
                {
                    "institution": "Westmoor College",
                    "degree": "Certificate",
                    "field_of_study": "Archival Studies",
                    "location": "Oslo, Norway",
                    "start_date": "2016-09",
                    "end_date": "2017-04",
                    "graduation_date": None,
                    "gpa": None,
                    "honors": [],
                },
            ]
        },
    },
    {
        "id": "fresh-work-01",
        "task": "work_experience",
        "focus": "single role, conflicting current flag, duplicated responsibility, distractor education section",
        "resume": """WORK EXPERIENCE
Field Engineer, Fenwick Grid, Lisbon, full-time, 2019-04 to 2022-08
Responsibilities: maintained substations, reviewed schematics, reviewed schematics
Achievements: cut outage hours by 18%
Technical: SCADA, relay testing
is_current: true

EDUCATION
BSc, Electrical Engineering, 2015.
""",
        "expected": {
            "work_experience": [
                {
                    "job_title": "Field Engineer",
                    "company": "Fenwick Grid",
                    "location": "Lisbon",
                    "employment_type": "Full-time",
                    "start_date": "2019-04",
                    "end_date": "2022-08",
                    "is_current": False,
                    "description": None,
                    "responsibilities": ["maintained substations", "reviewed schematics"],
                    "achievements": ["cut outage hours by 18%"],
                    "skills_used": [],
                }
            ]
        },
    },
    {
        "id": "fresh-work-02",
        "task": "work_experience",
        "focus": "two roles, Ongoing end date with conflicting explicit end, missing dates, placeholders, distractor projects",
        "resume": """WORK EXPERIENCE
Platform Lead, Bramble Cloud, Remote, contractor, 2022-09 - Ongoing
- designed ingress
- reviewed runbooks
end_date: 2024-01

Community Moderator, Open Forum
Location: not available
Employment type: part-time
- triaged reports
- triaged reports
Achievements: N/A

PROJECTS
Name: Bramble Dashboard
Description: internal metrics site
""",
        "expected": {
            "work_experience": [
                {
                    "job_title": "Platform Lead",
                    "company": "Bramble Cloud",
                    "location": "Remote",
                    "employment_type": "Contract",
                    "start_date": "2022-09",
                    "end_date": "Present",
                    "is_current": True,
                    "description": None,
                    "responsibilities": ["designed ingress", "reviewed runbooks"],
                    "achievements": [],
                    "skills_used": [],
                },
                {
                    "job_title": "Community Moderator",
                    "company": "Open Forum",
                    "location": None,
                    "employment_type": "Part-time",
                    "start_date": None,
                    "end_date": None,
                    "is_current": None,
                    "description": None,
                    "responsibilities": ["triaged reports"],
                    "achievements": [],
                    "skills_used": [],
                },
            ]
        },
    },
    {
        "id": "fresh-projects-01",
        "task": "projects",
        "focus": "full metadata, repeated technology, placeholder technology, distractor certifications section",
        "resume": """PROFILE
Iris Delacroix

PROJECTS
Project: Tidal Ledger
Role: Lead engineer
Description: double-entry prototype for cooperatives.
Technologies: Go, Go, CockroachDB, N/A
Start: 2021-03
End: 2023-07
URL: https://example.org/tidal

CERTIFICATIONS
Name: Cloud Foundations
Type: certificate
Issuer: Example Institute
""",
        "expected": {
            "projects": [
                {
                    "name": "Tidal Ledger",
                    "role": "Lead engineer",
                    "description": "double-entry prototype for cooperatives",
                    "technologies": ["Go", "CockroachDB"],
                    "start_date": "2021-03",
                    "end_date": "2023-07",
                    "url": "https://example.org/tidal",
                }
            ]
        },
    },
    {
        "id": "fresh-projects-02",
        "task": "projects",
        "focus": "two projects, bare-month start, Ongoing end, placeholder description and URL",
        "resume": """PROJECTS
Name: Beacon Mapper
Description: offline map synchronizer.
Technologies: Kotlin, SQLite, SQLite
Start: 04
End: to date
URL: -

Name: Quiet Ledger
Description: N/A
Technologies: none
""",
        "expected": {
            "projects": [
                {
                    "name": "Beacon Mapper",
                    "role": None,
                    "description": "offline map synchronizer",
                    "technologies": ["Kotlin", "SQLite"],
                    "start_date": None,
                    "end_date": "Present",
                    "url": None,
                },
                {
                    "name": "Quiet Ledger",
                    "role": None,
                    "description": None,
                    "technologies": [],
                    "start_date": None,
                    "end_date": None,
                    "url": None,
                },
            ]
        },
    },
    {
        "id": "fresh-certifications-01",
        "task": "certifications",
        "focus": "exact duplicate entry removed, conflicting dates kept as stated, type canonicalization, placeholder fields, distractor education",
        "resume": """CERTIFICATIONS
Name: Estuary Safety Officer
Type: certification
Issuer: Port Authority
Issue date: 2022-05
Expiry date: 2021-01
Credential ID: ESO-77
Description: harbour safety

Name: Estuary Safety Officer
Type: certification
Issuer: Port Authority
Issue date: 2022-05
Expiry date: 2021-01
Credential ID: ESO-77
Description: harbour safety

Name: River Survey Endorsement
Type: endorsement
Issuer: Inland Board
Issue date: -
Expiry date: N/A
Credential ID: none
Description: -

EDUCATION
BSc, Surveying, 2011.
""",
        "expected": {
            "certifications": [
                {
                    "name": "Estuary Safety Officer",
                    "type": "Certification",
                    "issuer": "Port Authority",
                    "issue_date": "2022-05",
                    "expiry_date": "2021-01",
                    "credential_id": "ESO-77",
                    "description": "harbour safety",
                },
                {
                    "name": "River Survey Endorsement",
                    "type": "Endorsement",
                    "issuer": "Inland Board",
                    "issue_date": None,
                    "expiry_date": None,
                    "credential_id": None,
                    "description": None,
                },
            ]
        },
    },
    {
        "id": "fresh-certifications-02",
        "task": "certifications",
        "focus": "explicitly empty certification section, award distractor that must not be extracted",
        "resume": """PROFILE
Hugo Mendes

AWARDS
- Safety Certificate of the Year

CERTIFICATIONS
No certifications listed in this profile.
""",
        "expected": {"certifications": []},
    },
]

if __name__ == "__main__":
    print(len(FRESH_VALIDATION_CASES))
