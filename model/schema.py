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
    end: str  # YYYY-MM, YYYY, or Present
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
