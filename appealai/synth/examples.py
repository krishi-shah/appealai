"""The writer example record, kept free of heavy imports so the Kaggle teacher job can load it."""

from typing import Any

from pydantic import BaseModel


class WriterExample(BaseModel):
    key: str
    report_year: int
    review_type: str
    messages: list[dict[str, str]]
    evidence: dict[str, dict[str, Any]]
    required_criteria: list[str]
    source_reasoning: str
