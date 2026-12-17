from appealai.ingest.terms import candidate_drug_names, treatment_terms


class Fake:
    def __init__(self, facts, sub="Other", cat="Pharmacy"):
        self.case_facts, self.treatment_subcategory, self.treatment_category = facts, sub, cat


def test_drug_names_need_enough_cases_and_skip_common_words():
    cases = [Fake("The enrollee has requested coverage for Drugex.")] * 3 + [
        Fake("The patient requested the medication Rarex."),
        Fake("He requested treatment for Lyme disease."),
        Fake("He requested treatment for Lyme disease."),
        Fake("He requested treatment for Lyme disease."),
    ]
    assert candidate_drug_names(cases, min_cases=3) == ["Drugex"]


def test_treatment_terms_skip_vague_subcategories():
    cases = [
        Fake("", "Proton Beam Therapy", "Cancer Care"),
        Fake("", "Other"),
        Fake("", "Non-FDA Approved Use"),
    ]
    assert treatment_terms(cases) == ["proton beam therapy"]


def test_abbreviated_subcategories_are_spelled_out_and_slashes_dropped():
    cases = [Fake("", "Appld Behav Analysis"), Fake("", "RTC/ Admit")]
    assert treatment_terms(cases) == ["applied behavior analysis"]
