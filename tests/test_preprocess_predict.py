import base64
import io
import json
from datetime import date

import fitz
from fastapi.responses import JSONResponse

from model.model import Model

VALID = {
    "skills": ["Python", "Django"],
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
    "suggested_job_titles": ["Django Developer", "VP of Engineering"],
}


def _pdf_b64(text: str) -> str:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return base64.b64encode(buf.getvalue()).decode()


def test_preprocess_prefers_text_over_pdf():
    m = Model()
    out = m.preprocess(
        {
            "resume_text": "TEXT_WINS",
            "resume_pdf_b64": _pdf_b64("PDF_LOSES"),
        }
    )
    assert out["resume_text"] == "TEXT_WINS"


def test_predict_end_to_end_with_fake_llm():
    m = Model()
    m._model_name = "fake"
    m._as_of = date(2026, 7, 1)
    m._generate = lambda prompt: json.dumps(VALID)
    pre = m.preprocess({"resume_text": "Alice Python Django at Acme 2020-2023"})
    out = m.predict(pre)
    assert out["companies"] == ["Acme"]
    assert "VP of Engineering" not in out["suggested_job_titles"]
    assert out["years_of_experience"] == 3.0


def test_missing_input_is_400():
    m = Model()
    resp = m.preprocess({})
    assert isinstance(resp, JSONResponse)
    assert resp.status_code == 400
