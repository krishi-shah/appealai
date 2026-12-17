"""Texts are invented, but follow the layouts found in each era of the IMR data."""

import pytest

from appealai.ingest.findings_splitter import find_leaks, sentences, split_findings

CREDENTIALS = (
    "Credentials/Qualifications: The reviewer is board certified in neurology and is actively practicing. "
    "The reviewer is an expert in the treatment of the patient's medical condition."
)


def test_2003_layout_keeps_the_plans_reason_and_drops_the_outcome():
    s = split_findings(
        "A 61-year-old male enrollee requested coverage of the medication Drugex. The Health Plan denied the "
        "request indicating that the medication is not medically necessary.One physician reviewer performed an "
        "Independent Medical Review. The physician reviewer upheld the health plan's denial."
    )
    assert s.case_facts == (
        "A 61-year-old male enrollee requested coverage of the medication Drugex. The Health Plan denied the "
        "request indicating that the medication is not medically necessary."
    )
    assert "upheld" in s.reviewer_reasoning


def test_2008_layout_keeps_facts_that_follow_the_reviewer_found_that():
    s = split_findings(
        "A 30-year-old female enrollee has requested emergency services. Findings: The physician reviewer found "
        "that the patient was suffering from acute abdominal pain. A prudent layperson would seek attention."
    )
    assert s.case_facts == (
        "A 30-year-old female enrollee has requested emergency services. "
        "The patient was suffering from acute abdominal pain."
    )
    assert s.reviewer_reasoning == "A prudent layperson would seek attention."


def test_2016_layout_drops_headers_and_credentials():
    s = split_findings(
        "Nature of Statutory Criteria/Case Summary: An enrollee has requested tomosynthesis. Findings: Two "
        "physician reviewers found that there is sufficient support for the services. Final Result: The reviewers "
        "determined that the services were likely to be more beneficial. Therefore, the Health Plan's denial "
        "should be overturned. " + CREDENTIALS
    )
    assert s.case_facts == "An enrollee has requested tomosynthesis."
    assert "Final Result" not in s.reviewer_reasoning
    assert "board certified" not in s.reviewer_reasoning + s.case_facts
    assert s.thin_facts


def test_2025_layout_separates_interleaved_facts():
    s = split_findings(
        "Findings: The physician reviewer found that Nature of Statutory Criteria/Case Summary: A patient has "
        "requested authorization and coverage for Bonevia. Bonevia is an anabolic agent approved by regulators. "
        "In this case, the patient has a history of fracture and a T-score of -3.0. The provider recommended "
        "Bonevia after two failed medication trials. The literature supports its use. All told, the requested "
        "Bonevia is medically necessary for this patient.Final Result: The reviewer determined that the "
        "medication is medically necessary. " + CREDENTIALS
    )
    assert s.case_facts == (
        "A patient has requested authorization and coverage for Bonevia. In this case, the patient has a history "
        "of fracture and a T-score of -3.0. The provider recommended Bonevia after two failed medication trials."
    )
    assert s.reviewer_reasoning.startswith("Bonevia is an anabolic agent")


@pytest.mark.parametrize(
    "judgement",
    [
        "The patient meets the criteria for surgery.",
        "The patient is an appropriate candidate for the procedure.",
        "The records do not document a failed trial of therapy.",
        "There is no documentation that the patient tried physical therapy.",
        "The patient would benefit from the requested device.",
        "Thus, the patient required inpatient care.",
        "The alarm will permit her to have fewer low readings.",
        "The records suggest the services are for the patient's convenience.",
        "There are other proven therapies available to this patient.",
        "The patient's function is expected to improve with surgery.",
        "The test shows whether an individual patient falls into the low group.",
        "The patient could have been treated at a lower level of care.",
    ],
)
def test_judgements_about_the_patient_are_reasoning(judgement):
    s = split_findings("The patient has requested a brace. " + judgement)
    assert s.case_facts == "The patient has requested a brace."


def test_every_sentence_lands_on_exactly_one_side():
    text = (
        "The patient has requested a brace. He is 40 years old. Studies support bracing. Thus it is needed."
    )
    s = split_findings(text)
    assert sorted(sentences(s.case_facts) + sentences(s.reviewer_reasoning)) == sorted(sentences(text))


def test_numbered_reviewer_labels_are_dropped():
    s = split_findings("Physician 1: The patient is a 72-year-old man. Physician 2: He has back pain.")
    assert s.case_facts == "The patient is a 72-year-old man. He has back pain."


def test_initials_do_not_end_a_sentence():
    assert len(sentences("He had supervision by a B.C.B.A. (24 hours). He improved.")) == 2


def test_a_header_ends_the_sentence_before_it():
    s = split_findings("An enrollee has requested Drugex for 12 weeks Findings: Studies support its use.")
    assert s.case_facts == "An enrollee has requested Drugex for 12 weeks."
    assert s.reviewer_reasoning == "Studies support its use."


def test_sentences_split_after_a_closing_quote_and_before_one_letter_words():
    assert sentences('It said "get care."This patient did.A study agreed.') == [
        'It said "get care."',
        "This patient did.",
        "A study agreed.",
    ]


def test_sentences_handle_missing_spaces_abbreviations_and_decimals():
    assert sentences("Dr. Lee gave 2.5 mg vs. placebo (Roe, et al. 2019).The patient improved. OK") == [
        "Dr. Lee gave 2.5 mg vs. placebo (Roe, et al. 2019).",
        "The patient improved.",
        "OK",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "The denial was overturned.",
        "We overturn it.",
        "The denial is upheld.",
        "This upholds the plan.",
        "It should be covered.",
        "The physician reviewer found that it works.",
        "Three reviewers determined the care was needed.",
        "The requested drug is medically necessary.",
    ],
)
def test_find_leaks_catches_outcome_words(text):
    assert find_leaks(text)


def test_the_plans_own_denial_reason_is_not_a_leak():
    assert find_leaks("The Health Plan denied the request as not medically necessary.") == []
