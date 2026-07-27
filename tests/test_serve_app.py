import json
from datetime import date

import pytest
from fastapi.testclient import TestClient

from model.model import Model
from serve_app import app, model


@pytest.fixture
def client():
    stub = {
        "skills": ["Python"],
        "years_of_experience": 3,
        "companies": ["Acme"],
        "work_history": [
            {
                "company": "Acme",
                "title": "Eng",
                "start": "2020-01",
                "end": "2023-01",
                "employment_type": "full_time",
            }
        ],
        "suggested_job_titles": ["Python Engineer"],
    }
    model._model_name = "stub"
    model._as_of = date(2026, 7, 1)
    model._generate = lambda prompt: json.dumps(stub)
    model.load = lambda: None

    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["loaded"] is True


def test_predict_text(client):
    r = client.post("/predict", json={"resume_text": "Python engineer at Acme"})
    assert r.status_code == 200
    body = r.json()
    assert "Python" in body["skills"]
