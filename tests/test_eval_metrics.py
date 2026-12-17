import pytest

from appealai.agent.graph import AppealResult
from appealai.agent.schemas import AppealLetter, Claim, Paragraph, Problem, Quote, VerificationReport
from evals.metrics import aggregate, case_row


def claim(i: int) -> Claim:
    return Claim(text=f"c{i}", evidence_ids=["E1"], quotes=[Quote(evidence_id="E1", quote="x" * 20)])


def result(
    n_claims=4, problems=(), drafts=1, required=(), covered=(), letter=True, seconds=10.0
) -> AppealResult:
    report = VerificationReport(
        passed=not problems,
        problems=[Problem(code=c, message="m", claim_index=i) for c, i in problems],
        criteria_required=list(required),
        criteria_covered=list(covered),
    )
    return AppealResult(
        letter_text="",
        letter=AppealLetter(paragraphs=[Paragraph(claims=[claim(i) for i in range(n_claims)])])
        if letter
        else None,
        citations=[],
        verification=report,
        unresolved=[],
        review_type="medical_necessity",
        overturn_probability=None,
        drafts=drafts,
        timings={"retrieve": 1.0, "draft": seconds - 1.0},
    )


def test_case_row_counts_valid_and_unsupported_claims():
    r = result(problems=[("quote_mismatch", 0), ("no_citation", 0), ("unsupported_number", 2)], drafts=2)
    row = case_row("K1", r, tokens_per_second=12.5)
    assert row["claims"] == 4
    assert row["valid_citation_claims"] == 3  # claim 0 has a quote that does not match
    assert row["unsupported_claims"] == 2  # claims 0 and 2
    assert row["first_draft_pass"] is False and row["passed"] is False
    assert row["latency_s"] == pytest.approx(10.0)
    assert row["problem_codes"] == {"quote_mismatch": 1, "no_citation": 1, "unsupported_number": 1}


def test_first_draft_pass_needs_a_pass_on_the_first_try():
    assert case_row("K", result(drafts=1), None)["first_draft_pass"] is True
    assert case_row("K", result(drafts=2), None)["first_draft_pass"] is False


def test_aggregate_pools_claims_and_reports_coverage_as_none_without_criteria():
    rows = [
        case_row("A", result(n_claims=4, problems=[("quote_mismatch", 1)]), 10.0),
        case_row("B", result(n_claims=6), 20.0),
        case_row("C", result(letter=False, problems=[("empty_letter", None)], drafts=2), None),
    ]
    agg = aggregate(rows, n_boot=200)
    assert agg["n_cases"] == 3
    assert agg["letters_produced"] == pytest.approx(2 / 3)
    assert agg["citation_validity"]["value"] == pytest.approx(9 / 10)
    assert agg["first_draft_pass_rate"]["value"] == pytest.approx(1 / 3)
    assert agg["criteria_coverage"] is None
    assert agg["tokens_per_second_mean"] == pytest.approx(15.0)
    lo, hi = agg["citation_validity"]["ci"]
    assert lo <= 0.9 <= hi


def test_aggregate_criteria_coverage_when_criteria_exist():
    rows = [
        case_row("A", result(required=["C1", "C2"], covered=["C1"]), None),
        case_row("B", result(required=["C3"], covered=["C3"]), None),
    ]
    assert aggregate(rows, n_boot=0)["criteria_coverage"]["value"] == pytest.approx(2 / 3)
