from appealai.ingest.demo_denials import INSURERS, render_denial, requested_service
from appealai.ingest.findings_splitter import sentences
from appealai.ingest.splits import CaseRecord

REASONING = "Studies show the brace helps. Therefore the denial should be overturned."


def record(review_type="medical_necessity") -> CaseRecord:
    return CaseRecord(
        key="MN22-1",
        reference_id="MN22-1",
        report_year=2022,
        diagnosis_category="Orth/Musculoskeletal",
        diagnosis_subcategory="Knee",
        treatment_category="DME",
        treatment_subcategory="Brace",
        review_type=review_type,
        overturned=True,
        partially_overturned=False,
        age_range="41 to 50",
        gender="Female",
        findings="",
        case_facts="The patient has requested authorization and coverage for a custom knee brace. She has a torn ligament.",
        reviewer_reasoning=REASONING,
        thin_facts=True,
    )


def test_same_seed_gives_the_same_letter():
    assert render_denial(record(), 3) == render_denial(record(), 3)
    assert {render_denial(record(), s).letter for s in range(6)} != {render_denial(record(), 0).letter}


def test_letter_is_marked_synthetic_uses_a_fictional_insurer_and_never_the_reviewers_reasoning():
    d = render_denial(record(), 1)
    assert d.synthetic is True
    assert d.insurer in INSURERS
    assert d.insurer in d.letter
    for s in sentences(REASONING):
        assert s not in d.letter and s not in d.case_summary
    assert "custom knee brace" in d.letter


def test_denial_reason_follows_review_type():
    assert "experimental" in render_denial(record("experimental"), 0).letter.lower()
    assert "medically necessary" in render_denial(record("medical_necessity"), 0).letter.lower()
    assert "urgent" in render_denial(record("urgent_care"), 0).letter.lower()


def test_requested_service_is_cut_from_the_request_sentence():
    assert (
        requested_service("An enrollee has requested authorization and coverage for Drugex 10 mg.")
        == "Drugex 10 mg"
    )
    assert requested_service("He is 40.") is None
