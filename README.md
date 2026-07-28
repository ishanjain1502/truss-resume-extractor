# AI Resume Skill Extractor (Truss learning project)

Extract **skills**, **years of experience** (full-time only), **companies**, **work history**, and **suggested job titles** from a resume (plain text or digital PDF). Packaged as a Truss-style `Model` with a FastAPI wrapper for local serve and Render deploy.

Design spec: `docs/superpowers/specs/2026-07-28-ai-resume-skill-extractor-design.md`

## Quick start (local)

```bash
python -m pip install -r requirements.txt
pytest -q
```

Unit tests use a **stub LLM** — no model download required.

### Run the API server

```bash
uvicorn serve_app:app --host 0.0.0.0 --port 8000
```

First startup downloads **Qwen2.5-0.5B-Instruct** (~1GB) and loads it once into memory. For better quality on a larger machine:

```bash
set MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
uvicorn serve_app:app --host 0.0.0.0 --port 8000
```

### CLI

```bash
python -m clients.cli data/samples/mid_backend.txt
python -m clients.cli data/samples/mid_backend.pdf
set PREDICT_URL=http://127.0.0.1:8000
```

### Web UI

In a second terminal (with API running):

```bash
set PREDICT_URL=http://127.0.0.1:8000
uvicorn clients.web.app:app --host 0.0.0.0 --port 8080
```

Open http://127.0.0.1:8080 — the page pings `/health` on load to warm the model.

## Truss layout

```
model/model.py     load / preprocess / predict
config.yaml        Truss resources + dependencies
serve_app.py       FastAPI wrapper for Render/local HTTP
clients/cli.py     CLI client
clients/web/       Minimal upload UI
```

Optional: from repo root, `truss serve` if Truss CLI is installed and recognizes this package.

## API

**POST `/predict`**

```json
{
  "resume_text": "optional",
  "resume_pdf_b64": "optional base64 PDF"
}
```

If both are sent, **text wins**. Scanned PDFs (no embedded text) return **422** in v1.

**GET `/health`** — readiness / warmup check.

## Render deploy

1. Push repo to GitHub.
2. Create a **Web Service** on Render using the `Dockerfile`.
3. Set env `MODEL_ID` (default `Qwen/Qwen2.5-0.5B-Instruct`).
4. Plan for **≥2–4GB RAM** on CPU for 0.5B; free tier may sleep — first request after idle is slow.
5. Point clients at the Render URL: `PREDICT_URL=https://your-service.onrender.com`.

## Pipeline (path A)

1. `preprocess` — PDF text extract or use pasted text
2. `predict` — single LLM JSON extract + two-pass repair on validation failure
3. `postprocess` — skill synonym merge, companies derive, title skill-overlap filter, full-time YOE union

Path B/C (multi-step agent, tools) can grow inside `predict` without changing the response schema.

## Sample data

```bash
python scripts/make_sample_pdf.py
```

- `data/samples/mid_backend.txt` — sample resume
- `data/golden/mid_backend.json` — golden expectations for stub tests

## Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `MODEL_ID` | `Qwen/Qwen2.5-0.5B-Instruct` | Hugging Face model id |
| `PREDICT_URL` | `http://127.0.0.1:8000` | Target API for CLI/web |
