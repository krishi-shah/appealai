import pytest

from appealai.agent.evidence import EvidenceStore
from appealai.agent.numbers import supported
from appealai.agent.schemas import AppealLetter, Claim, Paragraph, Quote
from appealai.agent.verify import verify

POLICY = "Coverage requires failure of two inhaled steroids over 3 months."
FACTS = "The patient has used fluticasone 250 mcg and budesonide since 3/4/2022."


@pytest.fixture
def store() -> EvidenceStore:
    s = EvidenceStore()
    assert s.add("P", POLICY, source={"doc_id": "NCD_1"}, criterion_id="NCD_1_C1") == "P1"
    assert s.add("R", FACTS, source={"field": "case_facts"}) == "R1"
    return s


def letter(*claims: Claim) -> AppealLetter:
    return AppealLetter(paragraphs=[Paragraph(claims=list(claims))])


def good_claim(**changes) -> Claim:
    base = dict(
        text="The patient has tried two inhaled steroids, fluticasone and budesonide, since March 4, 2022.",
        evidence_ids=["R1", "P1"],
        quotes=[
            Quote(evidence_id="R1", quote="used fluticasone 250 mcg and budesonide"),
            Quote(evidence_id="P1", quote="failure of two inhaled steroids"),
        ],
        criterion_ids=["NCD_1_C1"],
    )
    return Claim(**{**base, **changes})


def codes(report) -> list[str]:
    return sorted(p.code for p in report.problems)


def test_a_good_letter_passes(store):
    report = verify(letter(good_claim()), store, ["NCD_1_C1"])
    assert report.passed, report.problems
    assert report.criteria_covered == ["NCD_1_C1"]


def test_unknown_evidence_id(store):
    assert codes(verify(letter(good_claim(evidence_ids=["R1", "P1", "E9"])), store, [])) == [
        "missing_evidence"
    ]


def test_claim_without_citation(store):
    assert "no_citation" in codes(
        verify(letter(good_claim(evidence_ids=[], quotes=[], criterion_ids=[])), store, [])
    )


def test_one_changed_character_in_a_quote_fails(store):
    q = [
        Quote(evidence_id="R1", quote="used fluticasone 250 mcg and Budesonide"),
        Quote(evidence_id="P1", quote="failure of two inhaled steroids"),
    ]
    assert codes(verify(letter(good_claim(quotes=q, criterion_ids=[])), store, [])) == ["quote_mismatch"]


def test_quote_must_come_from_an_id_the_claim_cites(store):
    q = [Quote(evidence_id="P1", quote="failure of two inhaled steroids")]
    report = verify(letter(good_claim(evidence_ids=["R1"], quotes=q, criterion_ids=[])), store, [])
    assert "quote_mismatch" in codes(report)


def test_a_very_short_quote_does_not_count_as_support(store):
    q = [Quote(evidence_id="R1", quote="budesonide")]
    report = verify(letter(good_claim(evidence_ids=["R1"], quotes=q, criterion_ids=[])), store, [])
    assert "no_citation" in codes(report)


def test_required_criterion_not_addressed(store):
    claim = good_claim(
        text="The patient has used fluticasone and budesonide.",
        evidence_ids=["R1"],
        quotes=[Quote(evidence_id="R1", quote="used fluticasone 250 mcg and budesonide")],
        criterion_ids=[],
    )
    # it also cites only case facts, which is its own problem
    assert codes(verify(letter(claim), store, ["NCD_1_C1"])) == ["criterion_uncovered", "no_outside_evidence"]


def test_criterion_counts_only_if_the_claim_cites_that_criterions_policy_text(store):
    claim = good_claim(
        evidence_ids=["R1"],
        quotes=[Quote(evidence_id="R1", quote="used fluticasone 250 mcg and budesonide")],
        criterion_ids=["NCD_1_C1"],
    )
    assert "criterion_uncovered" in codes(verify(letter(claim), store, ["NCD_1_C1"]))


def test_number_not_in_cited_evidence(store):
    claim = good_claim(text="The patient tried two inhaled steroids for 6 months.")
    assert codes(verify(letter(claim), store, ["NCD_1_C1"])) == ["unsupported_number"]


def test_empty_letter(store):
    assert codes(verify(AppealLetter(paragraphs=[]), store, [])) == ["empty_letter"]


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("10 mg daily", "dose of 10mg daily"),
        ("two prior surgeries", "2 prior surgeries"),
        ("2 prior surgeries", "two prior surgeries"),
        ("on March 4, 2022", "seen 3/4/2022"),
        ("on 3/4/2022", "seen on March 4, 2022"),
        ("since 2022-03-04", "since 03/04/2022"),
        ("in March 2022", "seen 3/4/2022"),
        ("a BMI of 25.1", "BMI of 25.08 kg/m2"),
        ("1,200 units", "1200 units"),
        ("at L4-L5", "disc at L4-L5"),
        ("50% relief", "50 percent relief"),
        ("two hundred units", "200 units"),
        ("200 units", "two hundred units"),
        ("twenty-five visits", "25 visits"),
        ("one hundred and fifty mg", "150 mg"),
        ("fifteen sessions", "15 sessions"),
        ("seen on March 4", "visit 3/4/2022"),
        ("on 4 March", "visit on March 4, 2022"),
    ],
)
def test_same_number_in_another_form_is_supported(claim, evidence):
    assert supported(claim, [evidence]) == []


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("20 mg daily", "dose of 10mg daily"),
        ("three prior surgeries", "2 prior surgeries"),
        ("on March 5, 2022", "seen 3/4/2022"),
        ("a BMI of 26", "BMI of 25.08"),
        ("at L5-S1", "disc at L4-L5"),
        ("in 2021", "seen 3/4/2022"),
        ("three hundred units", "200 units"),
        ("twenty-six visits", "25 visits"),
        ("seen on March 5", "visit 3/4/2022"),
    ],
)
def test_a_different_number_is_not_supported(claim, evidence):
    assert supported(claim, [evidence]) != []


def test_a_repeated_claim_is_flagged(store):
    report = verify(
        letter(good_claim(), good_claim(text=good_claim().text.upper() + "  ")), store, ["NCD_1_C1"]
    )
    assert codes(report) == ["duplicate_claim"]
    assert report.problems[0].claim_index == 1


def test_a_letter_citing_only_case_facts_is_flagged(store):
    """Restating the case is not an appeal: at least one claim must cite policy, evidence or a won case."""
    only_facts = good_claim(
        text="The patient has used fluticasone and budesonide.",
        evidence_ids=["R1"],
        quotes=[Quote(evidence_id="R1", quote="used fluticasone 250 mcg and budesonide")],
        criterion_ids=[],
    )
    report = verify(letter(only_facts), store, [])
    assert codes(report) == ["no_outside_evidence"]
