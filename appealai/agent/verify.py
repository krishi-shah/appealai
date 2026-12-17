"""Deterministic checks on a drafted letter. No model is involved; these are what make a citation trustworthy."""

import re

from appealai.agent.evidence import EvidenceStore
from appealai.agent.numbers import supported
from appealai.agent.schemas import AppealLetter, Problem, VerificationReport

MIN_QUOTE_CHARS = 15
# R evidence restates the case; an appeal also needs policy (P), medical evidence (E) or a won case (W).
OUTSIDE_KINDS = ("P", "E", "W")


def _normalized(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def verify(letter: AppealLetter, store: EvidenceStore, required_criteria: list[str]) -> VerificationReport:
    problems: list[Problem] = []
    claims = letter.claims()
    if not claims:
        problems.append(Problem(code="empty_letter", message="The letter has no claims."))

    criterion_text = store.criterion_evidence()
    covered: set[str] = set()
    seen: set[str] = set()
    for i, claim in enumerate(claims):

        def problem(code, message, i=i):  # type: ignore[no-untyped-def]
            problems.append(Problem(code=code, message=f"Claim {i + 1}: {message}", claim_index=i))

        key = _normalized(claim.text)
        if key in seen:
            problem("duplicate_claim", "repeats an earlier claim.")
        seen.add(key)

        for ev_id in sorted(set(claim.evidence_ids) | {q.evidence_id for q in claim.quotes}):
            if ev_id not in store:
                problem("missing_evidence", f"cites {ev_id}, which does not exist.")

        usable_quotes = 0
        for q in claim.quotes:
            ev = store.get(q.evidence_id)
            if ev is None:
                continue
            if q.evidence_id not in claim.evidence_ids:
                problem("quote_mismatch", f"quotes {q.evidence_id} but does not cite it.")
            elif q.quote not in ev.text:
                problem("quote_mismatch", f"the quote is not in {q.evidence_id}: {q.quote[:120]!r}")
            elif len(q.quote) >= MIN_QUOTE_CHARS:
                usable_quotes += 1
        if not claim.evidence_ids:
            problem("no_citation", "cites no evidence.")
        elif not usable_quotes:
            problem(
                "no_citation",
                f"has no exact quote of at least {MIN_QUOTE_CHARS} characters from its evidence.",
            )

        sources = [ev.text for e in claim.evidence_ids if (ev := store.get(e))]
        for raw in supported(claim.text, sources):
            problem(
                "unsupported_number", f"{raw!r} is not in {', '.join(claim.evidence_ids) or 'any evidence'}."
            )

        for crit in claim.criterion_ids:
            if set(criterion_text.get(crit, [])) & set(claim.evidence_ids):
                covered.add(crit)

    cited = {e for c in claims for e in c.evidence_ids if e in store}
    if cited and not any(e.startswith(OUTSIDE_KINDS) for e in cited):
        problems.append(
            Problem(
                code="no_outside_evidence",
                message="The letter only restates the case: no claim cites policy, medical evidence or a won appeal.",
            )
        )

    for crit in required_criteria:
        if crit not in covered:
            problems.append(
                Problem(code="criterion_uncovered", message=f"No claim cites and addresses criterion {crit}.")
            )
    return VerificationReport(
        passed=not problems,
        problems=problems,
        criteria_required=list(required_criteria),
        criteria_covered=sorted(covered & set(required_criteria)),
    )
