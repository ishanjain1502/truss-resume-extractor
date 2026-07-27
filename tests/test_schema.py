import pytest
from pydantic import ValidationError

from model.schema import (
    EmploymentType,
    ExtractResponse,
    PredictRequest,
    WorkHistoryItem,
)


def test_predict_request_requires_one_field():
    with pytest.raises(ValidationError):
        PredictRequest()


def test_predict_request_text_only_ok():
    r = PredictRequest(resume_text="hello")
    assert r.resume_text == "hello"


def test_work_history_optional_client():
    item = WorkHistoryItem(
        company="Agency",
        title="Dev",
        start="2023-01",
        end="2023-12",
        employment_type=EmploymentType.contract,
        client="Globex",
    )
    assert item.client == "Globex"


def test_extract_response_roundtrip():
    payload = {
        "skills": ["Python"],
        "years_of_experience": 3,
        "companies": ["Acme"],
        "work_history": [
            {
                "company": "Acme",
                "title": "Engineer",
                "start": "2020-01",
                "end": "2023-01",
                "employment_type": "full_time",
            }
        ],
        "suggested_job_titles": ["Backend Engineer"],
        "meta": {"warnings": [], "model": "test", "repair_passes": 0},
    }
    resp = ExtractResponse.model_validate(payload)
    assert resp.years_of_experience == 3
