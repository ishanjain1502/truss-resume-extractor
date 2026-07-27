import json
import os
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

ROOT = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(ROOT / "templates"))

PREDICT_URL = os.environ.get("PREDICT_URL", "http://127.0.0.1:8000").rstrip("/")

app = FastAPI(title="Resume Extractor Web")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    health_status = "unknown"
    try:
        r = httpx.get(f"{PREDICT_URL}/health", timeout=30.0)
        health_status = "ready" if r.is_success else "error"
    except httpx.HTTPError:
        health_status = "warming"
    return templates.TemplateResponse(
        request,
        "index.html",
        {"predict_url": PREDICT_URL, "health_status": health_status},
    )


@app.post("/extract", response_class=HTMLResponse)
async def extract(
    request: Request,
    resume_text: str = Form(""),
    resume_file: UploadFile | None = File(None),
):
    payload: dict = {}
    if resume_text.strip():
        payload["resume_text"] = resume_text.strip()
    elif resume_file and resume_file.filename:
        data = await resume_file.read()
        if resume_file.filename.lower().endswith(".pdf"):
            import base64

            payload["resume_pdf_b64"] = base64.b64encode(data).decode()
        else:
            payload["resume_text"] = data.decode("utf-8", errors="replace")
    else:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "predict_url": PREDICT_URL,
                "health_status": "ready",
                "error": "Upload a file or paste resume text.",
                "result": None,
            },
        )

    try:
        r = httpx.post(f"{PREDICT_URL}/predict", json=payload, timeout=600.0)
        result = json.dumps(r.json(), indent=2)
        error = None if r.is_success else f"HTTP {r.status_code}"
    except httpx.HTTPError as exc:
        result = None
        error = f"Request failed: {exc}"

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "predict_url": PREDICT_URL,
            "health_status": "ready",
            "result": result,
            "error": error,
        },
    )
