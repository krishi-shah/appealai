"""Model judged metrics: key point recall against the held out reviewer reasoning, and a rubric.

The final judge is Phi-4 (MIT), a different model from the teacher, the training data filter
judge and the writer, so DPO is not graded by the judge it was optimized against. It runs on an
OpenAI compatible server (llama.cpp); until one is configured these metrics are reported as not run.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from appealai.agent.llm import ChatClient

SYSTEM = (
    "You grade appeal letters for denied health insurance claims. Answer with JSON that matches the schema."
)


class KeyPoint(BaseModel):
    text: str = Field(max_length=200)
    reachable: bool = Field(
        description="True if the point can be argued from the case facts and general medical knowledge; "
        "false if it relies on facts stated only in the reviewer's reasoning."
    )


class KeyPoints(BaseModel):
    points: list[KeyPoint] = Field(max_length=8)


class Coverage(BaseModel):
    covered: list[bool]


class Rubric(BaseModel):
    addresses_denial: int = Field(ge=1, le=5)
    persuasive: int = Field(ge=1, le=5)
    professional_tone: int = Field(ge=1, le=5)
    cites_correctly: int = Field(ge=1, le=5)


def _ask(llm: ChatClient, user: str, schema: type[BaseModel]) -> BaseModel:
    return llm.structured([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], schema)


def extract_key_points(llm: ChatClient, case_facts: str, reasoning: str) -> list[KeyPoint]:
    out = _ask(
        llm,
        "An independent reviewer overturned this denial. List the key points of the reviewer's reasoning "
        "(at most 8, one claim each). Mark each point reachable or not.\n\n"
        f"Case facts:\n{case_facts}\n\nReviewer's reasoning:\n{reasoning}",
        KeyPoints,
    )
    assert isinstance(out, KeyPoints)
    return out.points


def point_recall(llm: ChatClient, points: list[KeyPoint], letter_text: str) -> dict[str, float | int | None]:
    listed = "\n".join(f"{i + 1}. {p.text}" for i, p in enumerate(points))
    out = _ask(
        llm,
        f"For each numbered point, answer true if the letter makes that point, else false. "
        f"Return exactly {len(points)} answers in order.\n\nPoints:\n{listed}\n\nLetter:\n{letter_text}",
        Coverage,
    )
    assert isinstance(out, Coverage)
    if len(out.covered) != len(points):
        raise ValueError(f"the judge answered {len(out.covered)} times for {len(points)} points")
    reachable = [c for c, p in zip(out.covered, points, strict=True) if p.reachable]
    return {
        "all": sum(out.covered) / len(points) if points else None,
        "reachable": sum(reachable) / len(reachable) if reachable else None,
        "n_points": len(points),
        "n_reachable": len(reachable),
    }


def score_rubric(llm: ChatClient, denial_reason: str, case_facts: str, letter_text: str) -> Rubric:
    out = _ask(
        llm,
        "Score this appeal letter from 1 (poor) to 5 (excellent) on: addresses_denial (answers the plan's "
        "stated reason), persuasive, professional_tone, cites_correctly (claims rest on the cited sources).\n\n"
        f"The plan denied the claim because {denial_reason}.\n\nCase facts:\n{case_facts}\n\nLetter:\n{letter_text}",
        Rubric,
    )
    assert isinstance(out, Rubric)
    return out
