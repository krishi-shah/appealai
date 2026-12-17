"""Structured output for the appeal letter, and the verifier's report."""

from typing import Literal

from pydantic import BaseModel, Field


class Quote(BaseModel):
    evidence_id: str
    quote: str = Field(description="Words copied exactly from that evidence, at least 15 characters.")


class Claim(BaseModel):
    text: str = Field(description="One statement in the letter.")
    evidence_ids: list[str] = Field(description="Ids (P#, E#, R#, W#) of the evidence that supports it.")
    quotes: list[Quote]
    criterion_ids: list[str] = Field(default=[], description="Policy criterion ids this claim shows are met.")


class Paragraph(BaseModel):
    claims: list[Claim]


class AppealLetter(BaseModel):
    paragraphs: list[Paragraph]

    def claims(self) -> list[Claim]:
        return [c for p in self.paragraphs for c in p.claims]


ProblemCode = Literal[
    "missing_evidence",
    "no_citation",
    "quote_mismatch",
    "criterion_uncovered",
    "unsupported_number",
    "empty_letter",
]


class Problem(BaseModel):
    code: ProblemCode
    message: str
    claim_index: int | None = None


class VerificationReport(BaseModel):
    passed: bool
    problems: list[Problem]
    criteria_required: list[str]
    criteria_covered: list[str]
