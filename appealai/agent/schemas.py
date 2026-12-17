"""Structured output for the appeal letter, and the verifier's report."""

import copy
from typing import Any, Literal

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


# Bounds the grammar enforces while the model writes, so it cannot loop until it runs out of
# tokens (the base 1.5B model once listed E1, E2, ... E351 in one claim).
LIMITS = {
    "paragraphs": 4,
    "claims": 3,
    "text_chars": 280,
    "evidence_ids": 3,
    "quotes": 2,
    "quote_chars": 150,
    "criterion_ids": 3,
}
MIN_QUOTE_CHARS = 15


def letter_schema(evidence_ids: list[str], criterion_ids: list[str]) -> dict[str, Any]:
    """The AppealLetter JSON schema for one request: bounded, and only the ids that request has."""
    schema = copy.deepcopy(AppealLetter.model_json_schema())
    ids = sorted(set(evidence_ids))
    defs = schema["$defs"]
    schema["properties"]["paragraphs"].update(minItems=1, maxItems=LIMITS["paragraphs"])
    defs["Paragraph"]["properties"]["claims"].update(minItems=1, maxItems=LIMITS["claims"])
    claim = defs["Claim"]
    props = claim["properties"]
    props["text"].update(minLength=1, maxLength=LIMITS["text_chars"])
    props["evidence_ids"].update(
        items={"type": "string", "enum": ids}, minItems=1, maxItems=LIMITS["evidence_ids"]
    )
    props["quotes"].update(minItems=1, maxItems=LIMITS["quotes"])
    crit = props["criterion_ids"]
    crit.pop("default", None)
    if criterion_ids:
        crit.update(
            items={"type": "string", "enum": sorted(set(criterion_ids))}, maxItems=LIMITS["criterion_ids"]
        )
    else:
        crit.update(items={"type": "string"}, maxItems=0)
    claim["required"] = ["text", "evidence_ids", "quotes", "criterion_ids"]
    quote = defs["Quote"]["properties"]
    quote["evidence_id"].update(enum=ids)
    quote["quote"].update(minLength=MIN_QUOTE_CHARS, maxLength=LIMITS["quote_chars"])
    return schema


ProblemCode = Literal[
    "missing_evidence",
    "no_citation",
    "quote_mismatch",
    "criterion_uncovered",
    "unsupported_number",
    "empty_letter",
    "duplicate_claim",
    "no_outside_evidence",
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
