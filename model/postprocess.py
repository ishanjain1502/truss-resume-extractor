from __future__ import annotations

import re
from datetime import date, timedelta

from model.schema import EmploymentType, ExtractResponse, WorkHistoryItem

SKILL_ALIASES = {
    "react.js": "React",
    "reactjs": "React",
    "react": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "node": "Node.js",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
}

PRESTIGE_TOKENS = {"vp", "vice", "president", "chief", "ceo", "cto", "coo", "cfo", "director"}


def _canonical_skill(raw: str) -> str:
    key = re.sub(r"[^a-z0-9.+#]+", "", raw.strip().lower())
    return SKILL_ALIASES.get(key, raw.strip())


def normalize_skills(skills: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for skill in skills:
        canonical = _canonical_skill(skill)
        key = canonical.casefold()
        if key not in seen:
            seen.add(key)
            out.append(canonical)
    return out


def parse_month(value: str, as_of: date) -> date:
    value = value.strip()
    if value.lower() in {"present", "current", "now"}:
        return as_of
    if re.fullmatch(r"\d{4}", value):
        return date(int(value), 1, 1)
    match = re.fullmatch(r"(\d{4})-(\d{2})", value)
    if match:
        return date(int(match.group(1)), int(match.group(2)), 1)
    raise ValueError(f"Unsupported date format: {value}")


def _merge_intervals(intervals: list[tuple[date, date]]) -> list[tuple[date, date]]:
    if not intervals:
        return []
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_intervals[0]]
    for start, end in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end + timedelta(days=1):
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def compute_full_time_yoe(
    work_history: list[WorkHistoryItem], as_of: date
) -> float:
    intervals: list[tuple[date, date]] = []
    for item in work_history:
        if item.employment_type != EmploymentType.full_time:
            continue
        start = parse_month(item.start, as_of)
        end = parse_month(item.end, as_of)
        if end < start:
            continue
        intervals.append((start, end))
    merged = _merge_intervals(intervals)
    total_days = sum((end - start).days for start, end in merged)
    return round(total_days / 365.25, 1)


def derive_companies(work_history: list[WorkHistoryItem]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in work_history:
        name = item.company.strip()
        key = name.casefold()
        if name and key not in seen:
            seen.add(key)
            out.append(name)
    return out


def _title_tokens(title: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", title.lower()) if len(tok) > 2}


def filter_titles_by_skill_overlap(
    titles: list[str], skills: list[str], min_overlap: int = 1
) -> list[str]:
    skill_tokens: set[str] = set()
    for skill in skills:
        skill_tokens.update(_title_tokens(skill))
        skill_tokens.add(skill.casefold())

    filtered: list[str] = []
    for title in titles:
        title_tokens = _title_tokens(title)
        if any(token in PRESTIGE_TOKENS for token in title_tokens):
            continue
        overlap = sum(
            1
            for token in skill_tokens
            if token in title_tokens or token in title.casefold()
        )
        if overlap >= min_overlap:
            filtered.append(title.strip())
    return filtered


def apply_postprocess(
    raw: ExtractResponse, as_of: date | None = None
) -> ExtractResponse:
    as_of = as_of or date.today()
    skills = normalize_skills(raw.skills)
    companies = derive_companies(raw.work_history)
    yoe = compute_full_time_yoe(raw.work_history, as_of)
    titles = filter_titles_by_skill_overlap(raw.suggested_job_titles, skills)
    return ExtractResponse(
        skills=skills,
        years_of_experience=yoe,
        companies=companies,
        work_history=raw.work_history,
        suggested_job_titles=titles,
        meta=raw.meta,
    )
