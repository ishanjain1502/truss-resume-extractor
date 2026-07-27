from model.llm import extract_with_repair, parse_json_from_model

VALID = """{
  "skills": ["Python"],
  "years_of_experience": 3,
  "companies": ["Acme"],
  "work_history": [{
    "company": "Acme", "title": "Eng", "start": "2020-01", "end": "2023-01",
    "employment_type": "full_time"
  }],
  "suggested_job_titles": ["Backend Engineer"]
}"""


def test_parse_json_strips_fences():
    assert parse_json_from_model("```json\n" + VALID + "\n```")["skills"] == ["Python"]


def test_extract_succeeds_first_pass():
    def gen(prompt: str) -> str:
        return VALID

    resp, repairs, errors = extract_with_repair("resume", gen, model_name="fake")
    assert resp is not None
    assert repairs == 0
    assert errors == []


def test_extract_repairs_then_succeeds():
    calls = {"n": 0}

    def gen(prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "{not json"
        return VALID

    resp, repairs, errors = extract_with_repair("resume", gen, model_name="fake")
    assert resp is not None
    assert repairs == 1


def test_extract_fails_after_two_repairs():
    def gen(prompt: str) -> str:
        return "{bad"

    resp, repairs, errors = extract_with_repair("resume", gen, model_name="fake")
    assert resp is None
    assert repairs == 2
    assert errors
