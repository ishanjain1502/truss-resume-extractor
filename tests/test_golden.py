import json
from datetime import date
from pathlib import Path

from model.model import Model

ROOT = Path(__file__).resolve().parents[1]


def test_golden_mid_backend_with_stub_llm():
    text = (ROOT / "data/samples/mid_backend.txt").read_text(encoding="utf-8")
    expect = json.loads((ROOT / "data/golden/mid_backend.json").read_text())
    stub = {
        "skills": ["Python", "Django", "PostgreSQL", "React.js"],
        "years_of_experience": 3,
        "companies": ["Acme", "Globex"],
        "work_history": [
            {
                "company": "Startup Labs",
                "title": "Intern",
                "start": "2018-06",
                "end": "2018-08",
                "employment_type": "intern",
            },
            {
                "company": "Acme Corp",
                "title": "Software Engineer",
                "start": "2020-01",
                "end": "2023-01",
                "employment_type": "full_time",
            },
            {
                "company": "Globex",
                "title": "Freelance Developer",
                "start": "2024-01",
                "end": "Present",
                "employment_type": "freelance",
            },
        ],
        "suggested_job_titles": [
            "Backend Engineer",
            "Django Developer",
            "VP of Engineering",
        ],
    }
    m = Model()
    m._model_name = "stub"
    m._as_of = date(2026, 7, 1)
    m._generate = lambda p: json.dumps(stub)
    pre = m.preprocess({"resume_text": text})
    out = m.predict(pre)
    for skill in expect["must_include_skills"]:
        assert skill in out["skills"]
    assert expect["yoe_min"] <= out["years_of_experience"] <= expect["yoe_max"]
    for company in expect["must_include_companies"]:
        assert any(company in c for c in out["companies"])
    for bad in expect["forbidden_title_substrings"]:
        assert all(bad.lower() not in t.lower() for t in out["suggested_job_titles"])
