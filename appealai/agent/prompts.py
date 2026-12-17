"""Prompts for the writer. Training examples are built with these same functions, so the fine tuned model
sees exactly the format it is served with."""

from appealai.agent.evidence import EvidenceStore

SYSTEM = """You write appeal letters for denied health insurance claims.
Write as the patient's advocate, in a professional tone, and address the reason the plan gave for the denial.
Every claim must cite evidence ids from the list you are given and quote words copied exactly from that evidence
(at least 15 characters). Never state a number, date or code the cited evidence does not contain.
When a claim shows that a policy criterion is met, list that criterion id and cite its P evidence.
If the evidence cannot support a criterion, leave it out; do not invent support.
Answer with JSON that matches the schema."""

REVIEW_TYPE_TEXT = {
    "medical_necessity": "the service is not medically necessary",
    "experimental": "the service is experimental or investigational",
    "urgent_care": "the care was not urgent or emergency care",
}


def evidence_block(store: EvidenceStore) -> str:
    lines = []
    for ev in store.items.values():
        tag = f" (criterion {ev.criterion_id})" if ev.criterion_id else ""
        lines.append(f"[{ev.id}]{tag} {ev.text}")
    return "\n".join(lines)


def draft_messages(
    review_type: str, store: EvidenceStore, required_criteria: list[str]
) -> list[dict[str, str]]:
    """The case summary reaches the model only as R evidence, one sentence per id, so it is not sent twice."""
    criteria = ", ".join(required_criteria) if required_criteria else "none found"
    user = (
        f"Denial reason: the plan says {REVIEW_TYPE_TEXT[review_type]}.\n\n"
        f"Policy criteria to address: {criteria}\n\n"
        "Evidence (R = case facts from the case summary and the denial letter, P = coverage policy, "
        "E = medical evidence, W = similar appeals that were won):\n"
        f"{evidence_block(store)}\n\n"
        "Write the appeal letter."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def retry_message(problems: list[str]) -> dict[str, str]:
    listed = "\n".join(f"- {p}" for p in problems)
    return {
        "role": "user",
        "content": f"Your draft failed these checks:\n{listed}\n\nWrite a corrected letter.",
    }
