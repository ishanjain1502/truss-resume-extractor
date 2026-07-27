import json
import re
from typing import Callable

from pydantic import ValidationError

from model.schema import ExtractResponse, ResponseMeta

EXTRACT_SCHEMA_HINT = """{
  "skills": ["string"],
  "years_of_experience": 0,
  "companies": ["string"],
  "work_history": [{
    "company": "string",
    "title": "string",
    "start": "YYYY-MM",
    "end": "YYYY-MM or Present",
    "employment_type": "full_time|intern|contract|freelance",
    "client": "optional string"
  }],
  "suggested_job_titles": ["string"]
}"""


def build_extract_prompt(resume_text: str) -> str:
    return f"""Extract resume information and return ONLY valid JSON with this shape:
{EXTRACT_SCHEMA_HINT}

Rules:
- skills: open vocabulary from resume text
- years_of_experience: full-time roles only (exclude intern/co-op/trainee)
- companies: employer names from work history
- agency contract: company is the agency; optional client is end company
- freelance: company is the client/parent contractor
- suggested_job_titles: past titles plus adjacent next-step titles grounded in skills
- Do not include a meta field

Resume:
{resume_text}
"""


def build_repair_prompt_v1(broken: str, errors: list[str]) -> str:
    error_text = "\n".join(f"- {e}" for e in errors)
    return f"""Fix the JSON below to satisfy the schema. Return ONLY corrected JSON.
Schema:
{EXTRACT_SCHEMA_HINT}

Validation errors:
{error_text}

Broken JSON:
{broken}
"""


def build_repair_prompt_v2(broken: str, errors: list[str], resume_text: str) -> str:
    error_text = "\n".join(f"- {e}" for e in errors)
    return f"""Fix the JSON using the resume for grounding. Return ONLY corrected JSON.
Schema:
{EXTRACT_SCHEMA_HINT}

Validation errors:
{error_text}

Broken JSON:
{broken}

Resume:
{resume_text}
"""


def parse_json_from_model(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output")
    return json.loads(cleaned[start : end + 1])


def _validate_extract_payload(payload: dict, model_name: str) -> ExtractResponse:
    meta = ResponseMeta(warnings=[], model=model_name, repair_passes=0)
    return ExtractResponse.model_validate({**payload, "meta": meta})


def extract_with_repair(
    resume_text: str,
    generate_fn: Callable[[str], str],
    model_name: str,
) -> tuple[ExtractResponse | None, int, list[str]]:
    errors: list[str] = []
    broken = generate_fn(build_extract_prompt(resume_text))

    for attempt in range(3):
        try:
            payload = parse_json_from_model(broken)
            resp = _validate_extract_payload(payload, model_name)
            return resp, attempt, []
        except (ValueError, json.JSONDecodeError, ValidationError) as exc:
            errors = [str(exc)]
            if attempt == 0:
                broken = generate_fn(build_repair_prompt_v1(broken, errors))
            elif attempt == 1:
                broken = generate_fn(
                    build_repair_prompt_v2(broken, errors, resume_text)
                )
            else:
                return None, 2, errors

    return None, 2, errors
