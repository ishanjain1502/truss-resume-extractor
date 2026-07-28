# AI Resume Skill Extractor — Design Spec

**Date:** 2026-07-28  
**Status:** Approved for implementation planning  
**Goal:** Learn Truss by packaging a small CPU LLM and an extract → validate → (later agentic) pipeline; deploy local first, then Render.

## Purpose

Build a resume information-extraction service as a **single Truss package**. The product surface (skills, years, companies, suggested titles, JSON) is the vehicle; the learning goals are:

- Truss `load` / `preprocess` / `predict` packaging
- Small instruct model on CPU
- Stable JSON contract while growing from single-shot (A) → multi-step (B) → tool-using (C)
- Local serve, then Render as a persistent web service

## Architecture (Approach 1 — Monolithic Truss)

One deployable unit owns model weights, parsing, inference, validation, and postprocess. Thin CLI and web clients call the same `/predict` endpoint.

```
CLI / Web  →  Truss Model (load once, warm in-process)
                preprocess → predict → postprocess
                     ↓
                Stable JSON response
```

**Rejected alternatives:**
- Split FastAPI gateway + Truss LLM only — more deployables before Truss is learned
- Ollama sidecar — weak “package a model for Render” lesson

## Package layout

```
truss-test/
├── model/
│   ├── model.py          # load / preprocess / predict (+ postprocess hook)
│   ├── schema.py         # Pydantic request/response models
│   ├── prompts.py        # Extraction (and later repair/title) templates
│   └── postprocess.py    # Skill merge, title filter, companies derive, YOE checks
├── config.yaml           # Truss config, deps, resources
├── data/                 # Sample resumes for smoke/golden tests
├── clients/
│   ├── cli.py
│   └── web/              # Minimal upload UI
├── requirements.txt
└── README.md
```

## Runtime responsibilities

| Hook | Responsibility |
|------|----------------|
| `load()` | Load tokenizer + tiny instruct model once; keep in process memory for all requests |
| `preprocess` | Accept text and/or PDF; prefer text if both; digital PDF text extract only; cleanup; truncate to token budget; emit warnings |
| `predict` | Path A: single LLM extract → parse JSON → Pydantic validate → two-pass repair if needed |
| Postprocess | Synonym-collapse skills; derive `companies` from `work_history`; filter titles by skill overlap; optional YOE sanity vs full-time spans |

**Deterministic work stays in preprocess/postprocess; reasoning stays in predict.**

## Request contract

```json
{
  "resume_text": "optional plain text",
  "resume_pdf_b64": "optional base64-encoded PDF"
}
```

Rules:

- At least one field required
- If both present → use `resume_text`, ignore PDF
- Digital PDFs only in v1 (embedded text via pymupdf/pdfplumber)
- Near-empty extract → `422` with message that scanned/OCR PDFs are unsupported (OCR is a later enhancement)

## Response contract

Stable across paths A → B → C:

```json
{
  "skills": ["Python", "React", "PostgreSQL"],
  "years_of_experience": 5,
  "companies": ["Acme Corp", "Globex"],
  "work_history": [
    {
      "company": "Acme Corp",
      "title": "Software Engineer",
      "start": "2019-06",
      "end": "2022-08",
      "employment_type": "full_time"
    },
    {
      "company": "Staffing Agency LLC",
      "title": "Contract Developer",
      "start": "2023-01",
      "end": "2023-12",
      "employment_type": "contract",
      "client": "Globex"
    }
  ],
  "suggested_job_titles": ["Backend Engineer", "Full Stack Engineer"],
  "meta": {
    "warnings": [],
    "model": "Qwen2.5-0.5B-Instruct",
    "repair_passes": 0
  }
}
```

### Field semantics

| Field | Rule |
|-------|------|
| `skills` | Open-vocabulary extract; postprocess merges near-duplicates/synonyms (e.g. React.js / ReactJS / React) |
| `years_of_experience` | Single number; **full-time only**; exclude intern / co-op / trainee; compute as the **union of full-time date intervals** (no double-count on overlaps); `Present` anchored to a fixed `as_of` date for reproducibility |
| `companies` | Flat list derived from `work_history` |
| Agency → contract | `company` = agency (employer of record); optional `client` = end company |
| Freelance | `company` = client / parent contractor |
| `employment_type` | `full_time` \| `intern` \| `contract` \| `freelance` |
| `suggested_job_titles` | Hybrid: past titles + adjacent next-step titles; **filter by skill–title overlap** (first guardrail against prestige hallucination) |

## Pipeline (v1 = path A)

1. Client sends text and/or PDF
2. `preprocess` → clean resume text (+ warnings)
3. LLM single-shot structured extract
4. Parse + Pydantic validate
5. **Repair ladder**
   - Pass 1: broken JSON + validation errors only (cheap)
   - Pass 2: if still invalid or required fields missing → add original resume context
6. `postprocess` → skills merge, companies derive, title overlap filter, optional YOE check
7. Return JSON; set `meta.repair_passes`

### Growth path (same external JSON)

| Path | Inside `predict` | Client impact |
|------|------------------|---------------|
| A (v1) | Single extract + repair ladder | None |
| B | Explicit extract → validate → suggest titles (2–3 calls) | None |
| C | Tools: date math, skill alias lookup, company normalize | None; `meta` may log tool use |

## Errors

| Case | Response |
|------|----------|
| Neither text nor PDF | `400` |
| PDF with no usable digital text | `422` + clear “no OCR in v1” message |
| JSON still invalid after repair pass 2 | `422` + `meta.errors` (do not return untrusted partial success as 200) |
| Timeout / OOM | `503`; UI suggests retry / cold-start |

## Model & resources

- **v1 model:** Default **Qwen2.5-0.5B-Instruct** (Render disk/RAM friendly); use **1.5B** via `MODEL_ID` when storage allows. Pin Hugging Face revision in `config.yaml` for reproducibility.
- **Decoding:** Prefer constrained/JSON-friendly generation + low temperature + capped `max_tokens`; validate with Pydantic
- **Warmth:** `load()` once per process; do not reload weights per request
- **Cold start (Render free sleep):** UX warmup on page load (`/health` or light ping); optional keep-alive ping; consider smaller quantized variant if RAM is tight

## Clients

- **CLI:** `python -m clients.cli <resume.pdf|.txt>` → POST to `PREDICT_URL`
- **Web:** Minimal upload page → same endpoint; show cold-start messaging

## Testing

- Unit: preprocess precedence, PDF empty-text handling, schema, skill synonym merge, title overlap filter
- Smoke: one text resume + one digital PDF via CLI against local `truss serve`
- Golden set (3–5 resumes): YOE within ±1 of expected, required skills present, interns excluded from YOE, no absurd seniority titles for juniors

## Deploy path

1. Local: `truss serve` / predict until smoke + golden pass
2. Containerize the Truss package (or thin wrap of the same `Model` class)
3. Render Web Service with enough RAM for chosen model; persistent process so `load()` runs once per boot
4. Point CLI/web at Render URL via `PREDICT_URL`

## Out of scope (v1)

- True OCR / scanned PDFs (documented as later enhancement)
- Per-skill years of experience
- Auth, batch APIs, multi-tenant
- Baseten-specific platform APIs (optional later; Render is the first cloud target)

## Success criteria

- Local Truss serve returns valid schema JSON for sample resumes
- Model loads once and serves multiple requests without reload
- CLI and minimal web both work against local and Render URLs
- Design leaves clear hooks for path B/C without breaking the response contract
