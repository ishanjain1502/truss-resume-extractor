from datetime import date

from model.postprocess import (
    apply_postprocess,
    compute_full_time_yoe,
    derive_companies,
    filter_titles_by_skill_overlap,
    normalize_skills,
)
from model.schema import EmploymentType, ExtractResponse, ResponseMeta, WorkHistoryItem


def test_normalize_skills_merges_react_variants():
    assert normalize_skills(["React.js", "ReactJS", "React", "Python"]) == [
        "React",
        "Python",
    ]


def test_yoe_excludes_intern_and_unions_overlap():
    history = [
        WorkHistoryItem(
            company="A",
            title="Intern",
            start="2018-06",
            end="2018-08",
            employment_type=EmploymentType.intern,
        ),
        WorkHistoryItem(
            company="B",
            title="Eng",
            start="2019-01",
            end="2021-01",
            employment_type=EmploymentType.full_time,
        ),
        WorkHistoryItem(
            company="C",
            title="Eng",
            start="2020-01",
            end="2022-01",
            employment_type=EmploymentType.full_time,
        ),
    ]
    assert compute_full_time_yoe(history, as_of=date(2026, 7, 1)) == 3.0


def test_derive_companies_unique_order():
    history = [
        WorkHistoryItem(
            company="Acme",
            title="E",
            start="2019-01",
            end="2020-01",
            employment_type=EmploymentType.full_time,
        ),
        WorkHistoryItem(
            company="Acme",
            title="E2",
            start="2020-02",
            end="2021-01",
            employment_type=EmploymentType.full_time,
        ),
        WorkHistoryItem(
            company="Globex",
            title="C",
            start="2021-02",
            end="2022-01",
            employment_type=EmploymentType.contract,
            client="Other",
        ),
    ]
    assert derive_companies(history) == ["Acme", "Globex"]


def test_filter_titles_requires_skill_token_overlap():
    skills = ["Python", "Django", "PostgreSQL"]
    titles = ["Backend Engineer", "VP of Engineering", "Django Developer"]
    out = filter_titles_by_skill_overlap(titles, skills)
    assert "Django Developer" in out
    assert "VP of Engineering" not in out


def test_apply_postprocess_overwrites_companies_and_yoe():
    raw = ExtractResponse(
        skills=["React.js", "Python"],
        years_of_experience=99,
        companies=[],
        work_history=[
            WorkHistoryItem(
                company="Acme",
                title="Eng",
                start="2020-01",
                end="2023-01",
                employment_type=EmploymentType.full_time,
            )
        ],
        suggested_job_titles=["Python Engineer", "CEO"],
        meta=ResponseMeta(warnings=[], model="t", repair_passes=0),
    )
    out = apply_postprocess(raw, as_of=date(2026, 7, 1))
    assert out.companies == ["Acme"]
    assert out.years_of_experience == 3.0
    assert "React" in out.skills
    assert "CEO" not in out.suggested_job_titles
