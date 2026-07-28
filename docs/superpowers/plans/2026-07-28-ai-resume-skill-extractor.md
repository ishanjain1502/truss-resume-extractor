# AI Resume Skill Extractor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a monolithic Truss package that extracts skills, full-time YOE, companies/work history, and suggested job titles from resume text or digital PDFs, with CLI + minimal web clients, runnable locally then on Render.

**Architecture:** One Truss `Model` with `load` (warm Qwen2.5-0.5B), `preprocess` (text/PDF), `predict` (single-shot JSON + two-pass repair), and `postprocess` (skill merge, title overlap, companies derive, YOE union). Thin HTTP clients call `/predict`.

**Tech Stack:** Python 3.11+, Truss, PyTorch CPU + transformers, pydantic v2, pymupdf, pytest, FastAPI (web client only), httpx/requests (CLI).

## Global Constraints

- Default model: `Qwen/Qwen2.5-0.5B-Instruct` (override to `Qwen/Qwen2.5-1.5B-Instruct` via env `MODEL_ID` when disk/RAM allow)
- Pin HF revision in `config.yaml` / model constants once chosen at implement time
- Digital PDF text only in v1 — no OCR
- If both `resume_text` and `resume_pdf_b64` present → prefer text
- `years_of_experience` = union of **full_time** intervals only; exclude intern/co-op/trainee
- Agency contract: `company` = agency; optional `client` = end company
- Freelance: `company` = client/parent contractor
- Invalid JSON after repair pass 2 → HTTP 422 with `meta.errors` (use Starlette/FastAPI Response)
- Path A only in v1 (hooks for B/C allowed as comments/stubs, no multi-step agent yet)
- YAGNI: no auth, no batch API, no per-skill years

---

## File structure

```
truss-test/
├── config.yaml
├── model/
│   ├── __init__.py
│   ├── model.py              # Truss Model class
│   ├── schema.py             # Pydantic request/response
│   ├── prompts.py            # extract + repair prompts
│   ├── pdf_text.py           # digital PDF → text
│   ├── postprocess.py        # skills, titles, companies, YOE
│   └── llm.py                # generate() wrapper (testable)
├── clients/
│   ├── __init__.py
│   ├── cli.py
│   └── web/
│       ├── app.py            # FastAPI upload UI
│       ├── static/
│       └── templates/index.html
├── data/
│   ├── samples/
│   │   ├── mid_backend.txt
│   │   └── mid_backend.pdf   # generated in task
│   └── golden/
│       └── mid_backend.json  # expected ranges
├── tests/
│   ├── test_schema.py
│   ├── test_pdf_text.py
│   ├── test_postprocess.py
│   ├── test_prompts_repair.py
│   ├── test_preprocess_predict.py
│   └── test_golden.py
├── Dockerfile                # Render: serve Model via thin FastAPI
├── serve_app.py              # Render entry: wraps Model for HTTP
├── requirements.txt          # local test + clients
├── requirements-model.txt    # model runtime (also mirrored in config.yaml)
└── README.md
```

---

### Task 1: Scaffold Truss + dependencies

**Files:**
- Create: `config.yaml`
- Create: `model/__init__.py`
- Create: `requirements.txt`
- Create: `requirements-model.txt`
- Create: `tests/conftest.py`

**Interfaces:**
- Produces: installable deps; empty `model` package; Truss config with CPU resources and pip requirements

- [ ] **Step 1: Create config and requirement files**

`config.yaml`:

```yaml
model_name: resume-skill-extractor
python_version: py311
resources:
  cpu: "2"
  memory: 8Gi
  use_gpu: false
requirements:
  - torch==2.4.1
  - transformers==4.46.3
  - accelerate==1.1.1
  - pydantic==2.10.3
  - pymupdf==1.25.1
  - fastapi==0.115.6
  - uvicorn==0.34.0
runtime:
  predict_concurrency: 1
model_metadata:
  model_id: Qwen/Qwen2.5-1.5B-Instruct
  # Set after first successful download, e.g.:
  # model_revision: "<sha>"
```

`requirements-model.txt` — same package pins as `config.yaml` `requirements`.

`requirements.txt`:

```text
-r requirements-model.txt
truss>=0.9.0
pytest==8.3.4
httpx==0.28.1
python-multipart==0.0.20
jinja2==3.1.4
```

`model/__init__.py` — empty.

`tests/conftest.py`:

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
```

- [ ] **Step 2: Install and verify pytest discovers nothing yet**

```bash
python -m pip install -r requirements.txt
pytest --collect-only
```

Expected: exits 0, no tests collected (or only empty).

- [ ] **Step 3: Commit**

```bash
git add config.yaml model/__init__.py requirements.txt requirements-model.txt tests/conftest.py
git commit -m "chore: scaffold Truss config and Python dependencies"
```

---

### Task 2: Pydantic schema

**Files:**
- Create: `model/schema.py`
- Create: `tests/test_schema.py`

**Interfaces:**
- Produces:
  - `EmploymentType` enum: `full_time | intern | contract | freelance`
  - `WorkHistoryItem(company, title, start, end, employment_type, client: Optional[str]=None)`
  - `ResponseMeta(warnings: list[str], model: str, repair_passes: int, errors: Optional[list[str]]=None)`
  - `ExtractResponse(skills, years_of_experience, companies, work_history, suggested_job_titles, meta)`
  - `PredictRequest(resume_text: Optional[str]=None, resume_pdf_b64: Optional[str]=None)` with validator requiring at least one

- [ ] **Step 1: Write failing tests**

```python
# tests/test_schema.py
import pytest
from pydantic import ValidationError
from model.schema import PredictRequest, ExtractResponse, WorkHistoryItem, EmploymentType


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
```

- [ ] **Step 2: Run tests — expect fail**

```bash
pytest tests/test_schema.py -v
```

Expected: FAIL with `ModuleNotFoundError` or import error for `model.schema`.

- [ ] **Step 3: Implement `model/schema.py`**

```python
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, model_validator


class EmploymentType(str, Enum):
    full_time = "full_time"
    intern = "intern"
    contract = "contract"
    freelance = "freelance"


class WorkHistoryItem(BaseModel):
    company: str
    title: str
    start: str  # YYYY-MM or YYYY
    end: str    # YYYY-MM, YYYY, or Present
    employment_type: EmploymentType
    client: Optional[str] = None


class ResponseMeta(BaseModel):
    warnings: list[str] = Field(default_factory=list)
    model: str
    repair_passes: int = 0
    errors: Optional[list[str]] = None


class ExtractResponse(BaseModel):
    skills: list[str]
    years_of_experience: int | float
    companies: list[str]
    work_history: list[WorkHistoryItem]
    suggested_job_titles: list[str]
    meta: ResponseMeta


class PredictRequest(BaseModel):
    resume_text: Optional[str] = None
    resume_pdf_b64: Optional[str] = None

    @model_validator(mode="after")
    def require_one_input(self):
        text = (self.resume_text or "").strip()
        pdf = (self.resume_pdf_b64 or "").strip()
        if not text and not pdf:
            raise ValueError("Provide resume_text and/or resume_pdf_b64")
        return self
```

- [ ] **Step 4: Run tests — expect pass**

```bash
pytest tests/test_schema.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add model/schema.py tests/test_schema.py
git commit -m "feat: add Pydantic request and extract response schemas"
```

---

### Task 3: Digital PDF text extraction

**Files:**
- Create: `model/pdf_text.py`
- Create: `tests/test_pdf_text.py`

**Interfaces:**
- Produces: `extract_text_from_pdf_bytes(data: bytes) -> str`
- Produces: `MIN_TEXT_CHARS = 40` constant; callers treat shorter as unscannable/empty

- [ ] **Step 1: Write failing tests**

```python
# tests/test_pdf_text.py
import io
import pytest
from model.pdf_text import extract_text_from_pdf_bytes, MIN_TEXT_CHARS


def _make_pdf_with_text(text: str) -> bytes:
    import fitz  # pymupdf
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def test_extracts_embedded_text():
    pdf = _make_pdf_with_text("Alice Engineer Python Django")
    out = extract_text_from_pdf_bytes(pdf)
    assert "Alice" in out
    assert "Python" in out


def test_empty_pdf_returns_short_or_empty():
    import fitz
    doc = fitz.open()
    doc.new_page()
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    out = extract_text_from_pdf_bytes(buf.getvalue())
    assert len(out.strip()) < MIN_TEXT_CHARS
```

- [ ] **Step 2: Run — expect fail**

```bash
pytest tests/test_pdf_text.py -v
```

- [ ] **Step 3: Implement**

```python
# model/pdf_text.py
import fitz

MIN_TEXT_CHARS = 40


def extract_text_from_pdf_bytes(data: bytes) -> str:
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        parts = [page.get_text("text") for page in doc]
    finally:
        doc.close()
    return "\n".join(parts).strip()
```

- [ ] **Step 4: Run — expect pass**

```bash
pytest tests/test_pdf_text.py -v
```

- [ ] **Step 5: Commit**

```bash
git add model/pdf_text.py tests/test_pdf_text.py
git commit -m "feat: extract embedded text from digital PDFs"
```

---

### Task 4: Postprocess — skills, YOE, companies, titles

**Files:**
- Create: `model/postprocess.py`
- Create: `tests/test_postprocess.py`

**Interfaces:**
- Produces:
  - `normalize_skills(skills: list[str]) -> list[str]`
  - `derive_companies(work_history: list[WorkHistoryItem]) -> list[str]`
  - `compute_full_time_yoe(work_history, as_of: date) -> float` (union of intervals, round to 1 decimal or int years)
  - `filter_titles_by_skill_overlap(titles: list[str], skills: list[str], min_overlap: int = 1) -> list[str]`
  - `apply_postprocess(raw: ExtractResponse, as_of: date | None = None) -> ExtractResponse`

**Skill aliases (minimum map):**

```python
SKILL_ALIASES = {
    "react.js": "React",
    "reactjs": "React",
    "react": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "k8s": "Kubernetes",
}
```

- [ ] **Step 1: Write failing tests**

```python
# tests/test_postprocess.py
from datetime import date
from model.schema import EmploymentType, WorkHistoryItem, ExtractResponse, ResponseMeta
from model.postprocess import (
    normalize_skills,
    derive_companies,
    compute_full_time_yoe,
    filter_titles_by_skill_overlap,
    apply_postprocess,
)


def test_normalize_skills_merges_react_variants():
    assert normalize_skills(["React.js", "ReactJS", "React", "Python"]) == ["React", "Python"]


def test_yoe_excludes_intern_and_unions_overlap():
    history = [
        WorkHistoryItem(
            company="A", title="Intern", start="2018-06", end="2018-08",
            employment_type=EmploymentType.intern,
        ),
        WorkHistoryItem(
            company="B", title="Eng", start="2019-01", end="2021-01",
            employment_type=EmploymentType.full_time,
        ),
        WorkHistoryItem(
            company="C", title="Eng", start="2020-01", end="2022-01",
            employment_type=EmploymentType.full_time,
        ),
    ]
    # Union 2019-01 → 2022-01 = 3.0 years
    assert compute_full_time_yoe(history, as_of=date(2026, 7, 1)) == 3.0


def test_derive_companies_unique_order():
    history = [
        WorkHistoryItem(
            company="Acme", title="E", start="2019-01", end="2020-01",
            employment_type=EmploymentType.full_time,
        ),
        WorkHistoryItem(
            company="Acme", title="E2", start="2020-02", end="2021-01",
            employment_type=EmploymentType.full_time,
        ),
        WorkHistoryItem(
            company="Globex", title="C", start="2021-02", end="2022-01",
            employment_type=EmploymentType.contract, client="Other",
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
                company="Acme", title="Eng", start="2020-01", end="2023-01",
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
```

- [ ] **Step 2: Run — expect fail**

```bash
pytest tests/test_postprocess.py -v
```

- [ ] **Step 3: Implement `model/postprocess.py`**

Implement:

- `normalize_skills`: lower/strip, strip trailing `.js`/`js` where mapped, apply `SKILL_ALIASES`, dedupe preserving order
- `parse_month(s: str, as_of) -> date`: `"Present"`/`"present"` → `as_of`; `YYYY-MM` → day=1; `YYYY` → Jan 1
- `compute_full_time_yoe`: filter `employment_type == full_time`; convert to `[start, end]` intervals; merge overlaps; sum days / 365.25; round to 1 decimal
- `derive_companies`: unique `company` preserving first-seen order
- `filter_titles_by_skill_overlap`: tokenize title+skills on non-alnum; keep title if any skill token (len>2) appears in title tokens **or** any skill string casefold is substring of title casefold. Drop titles whose tokens include `{"vp","chief","ceo","cto","coo"}` unless YOE-style seniority later (for v1: drop those prestige tokens always when skill overlap alone wouldn’t save them — actually follow test: VP dropped because no skill overlap)
- `apply_postprocess`: normalize skills → recompute YOE → derive companies → filter titles → return new `ExtractResponse`

- [ ] **Step 4: Run — expect pass**

```bash
pytest tests/test_postprocess.py -v
```

- [ ] **Step 5: Commit**

```bash
git add model/postprocess.py tests/test_postprocess.py
git commit -m "feat: postprocess skills, YOE union, companies, title filters"
```

---

### Task 5: Prompts + JSON parse + repair ladder (mocked LLM)

**Files:**
- Create: `model/prompts.py`
- Create: `model/llm.py`
- Create: `tests/test_prompts_repair.py`

**Interfaces:**
- Produces:
  - `build_extract_prompt(resume_text: str) -> str`
  - `build_repair_prompt_v1(broken: str, errors: list[str]) -> str`
  - `build_repair_prompt_v2(broken: str, errors: list[str], resume_text: str) -> str`
  - `parse_json_from_model(text: str) -> dict` (strip fences, find first `{...}`)
  - `class LLMClient` with `generate(prompt: str) -> str` (real impl in Task 6)
  - `extract_with_repair(resume_text, generate_fn, model_name) -> tuple[ExtractResponse | None, int, list[str]]`

- [ ] **Step 1: Write failing tests with a fake generator**

```python
# tests/test_prompts_repair.py
from model.prompts import build_extract_prompt
from model.llm import parse_json_from_model, extract_with_repair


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
```

- [ ] **Step 2: Run — expect fail**

```bash
pytest tests/test_prompts_repair.py -v
```

- [ ] **Step 3: Implement prompts + repair**

`build_extract_prompt` must instruct:

- Return **only** JSON matching the schema fields (no meta)
- Full-time YOE semantics; exclude intern from YOE (model may still list intern in work_history)
- Agency = company; freelance company = client
- Hybrid suggested titles grounded in skills

`extract_with_repair`:

1. Call `generate(build_extract_prompt(...))`
2. Parse + `ExtractResponse.model_validate` after wrapping meta
3. On failure → repair v1 (broken + errors only)
4. On failure → repair v2 (+ resume)
5. Return `(None, 2, errors)` if still bad

Wrap validated body with `ResponseMeta(warnings=[], model=model_name, repair_passes=n)`.

- [ ] **Step 4: Run — expect pass**

```bash
pytest tests/test_prompts_repair.py -v
```

- [ ] **Step 5: Commit**

```bash
git add model/prompts.py model/llm.py tests/test_prompts_repair.py
git commit -m "feat: extraction prompts and two-pass JSON repair ladder"
```

---

### Task 6: Truss Model class (preprocess → predict → postprocess)

**Files:**
- Create: `model/model.py`
- Create: `tests/test_preprocess_predict.py`

**Interfaces:**
- Produces Truss `Model` with:
  - `__init__(self, **kwargs)`
  - `load(self)` — sets `self._generate` callable (real HF or injected)
  - `preprocess(self, request: dict) -> dict` — returns `{resume_text, warnings}` or raises/`status` error dict
  - `predict(self, payload: dict) -> dict | Response`
  - `postprocess(self, response)` — if using Truss hook: apply `apply_postprocess`; **or** call postprocess inside `predict` before return (either OK; prefer Truss `postprocess` method returning final dict)

**Error returns:** use `fastapi.Response` / `starlette.responses.JSONResponse` with status 400/422.

- [ ] **Step 1: Write failing tests using injected fake generate (no HF download)**

```python
# tests/test_preprocess_predict.py
import base64
import io
import fitz
from model.model import Model

VALID = {
    "skills": ["Python", "Django"],
    "years_of_experience": 3,
    "companies": ["Acme"],
    "work_history": [{
        "company": "Acme", "title": "Engineer", "start": "2020-01", "end": "2023-01",
        "employment_type": "full_time"
    }],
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
    m._loaded = True
    out = m.preprocess({
        "resume_text": "TEXT_WINS",
        "resume_pdf_b64": _pdf_b64("PDF_LOSES"),
    })
    assert out["resume_text"] == "TEXT_WINS"


def test_predict_end_to_end_with_fake_llm():
    import json
    m = Model()
    m._model_name = "fake"
    m._generate = lambda prompt: json.dumps(VALID)
    m._as_of = __import__("datetime").date(2026, 7, 1)
    pre = m.preprocess({"resume_text": "Alice Python Django at Acme 2020-2023"})
    raw = m.predict(pre)
    # If postprocess is separate Truss hook:
    if hasattr(m, "postprocess") and isinstance(raw, dict) and "meta" in raw:
        final = m.postprocess(raw)
    else:
        final = raw
    assert final["companies"] == ["Acme"]
    assert "VP of Engineering" not in final["suggested_job_titles"]
    assert final["years_of_experience"] == 3.0


def test_missing_input_is_400():
    m = Model()
    resp = m.preprocess({})
    # preprocess may return error structure OR predict handles validation
    # Prefer: PredictRequest validation in preprocess → JSONResponse 400
    assert getattr(resp, "status_code", None) == 400 or resp.get("error")
```

Adjust assertions to match the chosen error style in implementation (prefer `JSONResponse`).

- [ ] **Step 2: Run — expect fail**

```bash
pytest tests/test_preprocess_predict.py -v
```

- [ ] **Step 3: Implement `model/model.py`**

Skeleton:

```python
import base64
import os
from datetime import date
from fastapi.responses import JSONResponse
from model.schema import PredictRequest
from model.pdf_text import extract_text_from_pdf_bytes, MIN_TEXT_CHARS
from model.llm import extract_with_repair
from model.postprocess import apply_postprocess


class Model:
    def __init__(self, **kwargs):
        self._config = kwargs.get("config") or {}
        self._model = None
        self._tokenizer = None
        self._generate = None
        self._model_name = os.environ.get(
            "MODEL_ID",
            (self._config.get("model_metadata") or {}).get(
                "model_id", "Qwen/Qwen2.5-1.5B-Instruct"
            ),
        )
        self._as_of = date.today()

    def load(self):
        # Task 7 fills real HF load; for unit tests, tests set self._generate
        if self._generate is None:
            self._load_hf()

    def _load_hf(self):
        raise NotImplementedError  # Task 7

    def preprocess(self, request):
        try:
            req = PredictRequest.model_validate(request or {})
        except Exception as e:
            return JSONResponse({"error": str(e), "meta": {"errors": [str(e)]}}, status_code=400)

        warnings = []
        text = (req.resume_text or "").strip()
        if text:
            return {"resume_text": text, "warnings": warnings}

        raw = base64.b64decode(req.resume_pdf_b64)
        extracted = extract_text_from_pdf_bytes(raw)
        if len(extracted) < MIN_TEXT_CHARS:
            return JSONResponse(
                {
                    "error": "No extractable digital text; scanned/OCR PDFs unsupported in v1",
                    "meta": {"errors": ["empty_pdf_text"]},
                },
                status_code=422,
            )
        # truncate ~12k chars for small context
        if len(extracted) > 12000:
            extracted = extracted[:12000]
            warnings.append("truncated")
        return {"resume_text": extracted, "warnings": warnings}

    def predict(self, payload):
        if isinstance(payload, JSONResponse):
            return payload
        resume_text = payload["resume_text"]
        warnings = list(payload.get("warnings") or [])
        resp, repairs, errors = extract_with_repair(
            resume_text, self._generate, model_name=self._model_name
        )
        if resp is None:
            return JSONResponse(
                {"error": "extract_failed", "meta": {"errors": errors, "repair_passes": repairs}},
                status_code=422,
            )
        resp.meta.warnings.extend(warnings)
        resp.meta.repair_passes = repairs
        return apply_postprocess(resp, as_of=self._as_of).model_dump()
```

Note: If Truss auto-chains `postprocess`, keep `predict` returning pre-postprocess and implement `postprocess(self, response)`. Unit tests should match the chosen pattern. **Prefer calling `apply_postprocess` inside `predict`** so Render’s thin wrapper (Task 9) stays simple if it only calls `predict`.

- [ ] **Step 4: Run unit tests without HF**

```bash
pytest tests/test_preprocess_predict.py tests/test_schema.py tests/test_postprocess.py tests/test_pdf_text.py tests/test_prompts_repair.py -v
```

Expected: PASS (with `_load_hf` unused when `_generate` injected; `load()` not required in these tests).

- [ ] **Step 5: Commit**

```bash
git add model/model.py tests/test_preprocess_predict.py
git commit -m "feat: wire Truss Model preprocess and predict pipeline"
```

---

### Task 7: Hugging Face CPU load + generate

**Files:**
- Modify: `model/model.py` (`_load_hf`, `_generate` closure)
- Modify: `model/llm.py` if needed

**Interfaces:**
- Produces: `load()` downloads/loads tokenizer+model on CPU once; `self._generate(prompt: str) -> str` uses chat template, `temperature=0.1`, `max_new_tokens=1024`

- [ ] **Step 1: Implement `_load_hf`**

```python
def _load_hf(self):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = (self._config.get("model_metadata") or {}).get("model_revision")
    kwargs = {"trust_remote_code": True}
    if revision:
        kwargs["revision"] = revision
    self._tokenizer = AutoTokenizer.from_pretrained(self._model_name, **kwargs)
    self._model = AutoModelForCausalLM.from_pretrained(
        self._model_name,
        torch_dtype=torch.float32,
        device_map="cpu",
        **kwargs,
    )
    self._model.eval()

    def generate(prompt: str) -> str:
        messages = [
            {"role": "system", "content": "You extract structured JSON from resumes. Reply with JSON only."},
            {"role": "user", "content": prompt},
        ]
        input_ids = self._tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        with torch.no_grad():
            out = self._model.generate(
                input_ids=input_ids,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.1,
                top_p=0.9,
            )
        gen = out[0][input_ids.shape[-1]:]
        return self._tokenizer.decode(gen, skip_special_tokens=True)

    self._generate = generate
```

- [ ] **Step 2: Manual smoke (optional if machine can download ~3GB)**

```bash
python -c "from model.model import Model; m=Model(); m.load(); print(m._generate('Return {\"ok\": true} as JSON')[:200])"
```

Expected: model loads once; prints some text.

If RAM insufficient, set `MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct` and update `config.yaml` metadata.

- [ ] **Step 3: Pin revision in config after first successful resolve**

Record the resolved commit SHA into `model_metadata.model_revision`.

- [ ] **Step 4: Commit**

```bash
git add model/model.py config.yaml
git commit -m "feat: load Qwen2.5 instruct model on CPU in Truss load()"
```

---

### Task 8: Sample data + golden eval

**Files:**
- Create: `data/samples/mid_backend.txt`
- Create: `data/golden/mid_backend.json`
- Create: `scripts/make_sample_pdf.py`
- Create: `data/samples/mid_backend.pdf` (generated)
- Create: `tests/test_golden.py`

**Interfaces:**
- Golden JSON shape:

```json
{
  "must_include_skills": ["Python", "Django"],
  "yoe_min": 2,
  "yoe_max": 5,
  "must_include_companies": ["Acme"],
  "forbidden_title_substrings": ["VP", "Chief", "CEO"]
}
```

- [ ] **Step 1: Write sample resume text** (~1 page: intern 2018 + full-time Acme 2020–2023 Python/Django/Postgres + freelance Globex 2024)

- [ ] **Step 2: Generate PDF from text via script using pymupdf**

- [ ] **Step 3: Golden test that runs pipeline with **fake** LLM returning structured JSON derived from the sample (deterministic CI), plus a marked `@pytest.mark.integration` test that calls real model if `RUN_HF_GOLDEN=1`

```python
# tests/test_golden.py
import json
from pathlib import Path
import pytest
from model.model import Model
from model.postprocess import apply_postprocess
from model.schema import ExtractResponse, ResponseMeta
from datetime import date

ROOT = Path(__file__).resolve().parents[1]


def test_golden_mid_backend_with_stub_llm():
    text = (ROOT / "data/samples/mid_backend.txt").read_text(encoding="utf-8")
    expect = json.loads((ROOT / "data/golden/mid_backend.json").read_text())
    stub = {
        "skills": ["Python", "Django", "PostgreSQL", "React.js"],
        "years_of_experience": 3,
        "companies": ["Acme", "Globex"],
        "work_history": [
            {"company": "Startup", "title": "Intern", "start": "2018-06", "end": "2018-08", "employment_type": "intern"},
            {"company": "Acme", "title": "Software Engineer", "start": "2020-01", "end": "2023-01", "employment_type": "full_time"},
            {"company": "Globex", "title": "Freelance Developer", "start": "2024-01", "end": "Present", "employment_type": "freelance"},
        ],
        "suggested_job_titles": ["Backend Engineer", "Django Developer", "VP of Engineering"],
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
    for c in expect["must_include_companies"]:
        assert c in out["companies"]
    for bad in expect["forbidden_title_substrings"]:
        assert all(bad.lower() not in t.lower() for t in out["suggested_job_titles"])
```

- [ ] **Step 4: Run**

```bash
pytest tests/test_golden.py -v
```

- [ ] **Step 5: Commit**

```bash
git add data/ scripts/make_sample_pdf.py tests/test_golden.py
git commit -m "test: add sample resume and golden extraction checks"
```

---

### Task 9: Render/local HTTP wrapper + health

**Files:**
- Create: `serve_app.py`
- Create: `Dockerfile`
- Create: `.dockerignore`

**Why:** Truss `truss serve` is ideal locally/Baseten; Render needs a container entrypoint. Wrap the same `Model` class.

- [ ] **Step 1: Implement `serve_app.py`**

```python
import os
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from model.model import Model

app = FastAPI(title="Resume Skill Extractor")
model = Model(config={"model_metadata": {"model_id": os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")}})


@app.on_event("startup")
def startup():
    model.load()


@app.get("/health")
def health():
    return {"status": "ok", "model": model._model_name, "loaded": model._generate is not None}


@app.post("/predict")
async def predict(request: Request):
    body = await request.json()
    pre = model.preprocess(body)
    if isinstance(pre, JSONResponse):
        return pre
    out = model.predict(pre)
    return out
```

- [ ] **Step 2: Dockerfile**

```dockerfile
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
COPY requirements-model.txt .
RUN pip install --no-cache-dir -r requirements-model.txt
COPY model ./model
COPY serve_app.py .
ENV MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
ENV PORT=8000
EXPOSE 8000
CMD uvicorn serve_app:app --host 0.0.0.0 --port ${PORT}
```

Note: first boot downloads weights (slow). Document HF cache volume if desired later.

- [ ] **Step 3: Local wrapper smoke without full model (inject)** — optional unit test hitting `TestClient` with monkeypatched `model._generate`.

- [ ] **Step 4: Commit**

```bash
git add serve_app.py Dockerfile .dockerignore
git commit -m "feat: FastAPI serve wrapper and Dockerfile for Render"
```

---

### Task 10: CLI client

**Files:**
- Create: `clients/__init__.py`
- Create: `clients/cli.py`

**Interfaces:**
- `python -m clients.cli path [--url URL]` reads `.txt` or `.pdf`, POSTs JSON to `{url}/predict` (default `http://127.0.0.1:8000`)

- [ ] **Step 1: Implement CLI**

```python
# clients/cli.py
import argparse, base64, json, os, sys
from pathlib import Path
import httpx


def main():
    p = argparse.ArgumentParser(description="Resume skill extractor CLI")
    p.add_argument("path", type=Path)
    p.add_argument("--url", default=os.environ.get("PREDICT_URL", "http://127.0.0.1:8000"))
    args = p.parse_args()
    data = args.path.read_bytes()
    if args.path.suffix.lower() == ".pdf":
        payload = {"resume_pdf_b64": base64.b64encode(data).decode()}
    else:
        payload = {"resume_text": data.decode("utf-8", errors="replace")}
    r = httpx.post(f"{args.url.rstrip('/')}/predict", json=payload, timeout=600.0)
    print(json.dumps(r.json(), indent=2))
    sys.exit(0 if r.is_success else 1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Manual check against stub** — start uvicorn with monkeypatch OR document that CLI needs server up.

- [ ] **Step 3: Commit**

```bash
git add clients/
git commit -m "feat: CLI client for /predict"
```

---

### Task 11: Minimal web upload UI

**Files:**
- Create: `clients/web/app.py`
- Create: `clients/web/templates/index.html`

**Behavior:**
- Page load fetches `{PREDICT_URL}/health` (warmup messaging)
- Form: file upload OR textarea
- POST to local web app which forwards to Truss/serve `/predict`
- Show JSON + cold-start note if health was slow

- [ ] **Step 1: Implement minimal Jinja page + FastAPI**

Keep styling simple; one form; results `<pre>`.

- [ ] **Step 2: Commit**

```bash
git add clients/web/
git commit -m "feat: minimal web upload UI for resume extraction"
```

---

### Task 12: README + local/Render runbook

**Files:**
- Create: `README.md`

**Contents must include:**
1. What this is (Truss learning project)
2. `pip install -r requirements.txt`
3. Run unit tests: `pytest -q` (no HF)
4. Run server: `uvicorn serve_app:app --host 0.0.0.0 --port 8000` (first start downloads model)
5. Optional: `truss serve` from repo root if Truss packaging works with this layout
6. CLI + web usage with `PREDICT_URL`
7. Render: deploy Dockerfile, set `MODEL_ID`, plan ≥8GB RAM; free-tier sleep → use `/health` warmup
8. Path A→B→C growth notes pointing at design spec

- [ ] **Step 1: Write README**
- [ ] **Step 2: Run full unit suite**

```bash
pytest -q
```

Expected: all non-integration tests PASS.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: README with local and Render runbook"
```

---

## Spec coverage checklist

| Spec requirement | Task |
|------------------|------|
| Monolithic Truss Model | 1, 6, 7 |
| load once / warm | 7, 9 |
| preprocess text/PDF, prefer text | 3, 6 |
| digital PDF only | 3, 6 |
| Path A extract + 2-pass repair | 5, 6 |
| skills + synonym postprocess | 4 |
| YOE full-time union | 4 |
| companies + work_history + agency/freelance rules | 4, 5 (prompt) |
| suggested titles + skill overlap | 4, 5 |
| Stable JSON schema | 2 |
| 400/422 errors | 6, 9 |
| CLI + web | 10, 11 |
| Local then Render | 9, 12 |
| Golden/smoke tests | 8, 12 |
| No OCR / no path B-C implementation | out of scope (documented) |

## Execution handoff

Plan complete and saved to `docs/superpowers/plans/2026-07-28-ai-resume-skill-extractor.md`.

**Two execution options:**

1. **Subagent-Driven (recommended)** — fresh subagent per task, review between tasks  
2. **Inline Execution** — execute tasks in this session with executing-plans checkpoints  

Which approach?
