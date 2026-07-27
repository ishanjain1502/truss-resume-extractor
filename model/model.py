import base64
import os
from datetime import date

from fastapi.responses import JSONResponse

from model.llm import extract_with_repair
from model.pdf_text import MIN_TEXT_CHARS, extract_text_from_pdf_bytes
from model.postprocess import apply_postprocess
from model.schema import PredictRequest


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
        if self._generate is None:
            self._load_hf()

    def _load_hf(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        revision = (self._config.get("model_metadata") or {}).get("model_revision")
        kwargs: dict = {"trust_remote_code": True}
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
                {
                    "role": "system",
                    "content": (
                        "You extract structured JSON from resumes. Reply with JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ]
            input_ids = self._tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                out = self._model.generate(
                    input_ids=input_ids,
                    max_new_tokens=1024,
                    do_sample=True,
                    temperature=0.1,
                    top_p=0.9,
                )
            gen = out[0][input_ids.shape[-1] :]
            return self._tokenizer.decode(gen, skip_special_tokens=True)

        self._generate = generate

    def preprocess(self, request):
        try:
            req = PredictRequest.model_validate(request or {})
        except Exception as exc:
            return JSONResponse(
                {"error": str(exc), "meta": {"errors": [str(exc)]}},
                status_code=400,
            )

        warnings: list[str] = []
        text = (req.resume_text or "").strip()
        if text:
            if len(text) > 12000:
                text = text[:12000]
                warnings.append("truncated")
            return {"resume_text": text, "warnings": warnings}

        raw = base64.b64decode(req.resume_pdf_b64 or "")
        extracted = extract_text_from_pdf_bytes(raw)
        if len(extracted) < MIN_TEXT_CHARS:
            return JSONResponse(
                {
                    "error": (
                        "No extractable digital text; scanned/OCR PDFs unsupported in v1"
                    ),
                    "meta": {"errors": ["empty_pdf_text"]},
                },
                status_code=422,
            )
        if len(extracted) > 12000:
            extracted = extracted[:12000]
            warnings.append("truncated")
        return {"resume_text": extracted, "warnings": warnings}

    def predict(self, payload):
        if isinstance(payload, JSONResponse):
            return payload

        if not self._generate:
            return JSONResponse(
                {
                    "error": "model_not_loaded",
                    "meta": {"errors": ["Call load() before predict"]},
                },
                status_code=503,
            )

        resume_text = payload["resume_text"]
        warnings = list(payload.get("warnings") or [])
        resp, repairs, errors = extract_with_repair(
            resume_text,
            self._generate,
            model_name=self._model_name,
        )
        if resp is None:
            return JSONResponse(
                {
                    "error": "extract_failed",
                    "meta": {"errors": errors, "repair_passes": repairs},
                },
                status_code=422,
            )

        resp.meta.warnings.extend(warnings)
        resp.meta.repair_passes = repairs
        return apply_postprocess(resp, as_of=self._as_of).model_dump()
