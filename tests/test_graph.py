"""The appeal graph with a scripted model, so it runs without a model server."""

from appealai.agent.graph import Deps, run_appeal
from appealai.agent.llm import DraftError
from appealai.agent.schemas import AppealLetter, Claim, Paragraph, Quote
from appealai.retrieval.search import Hit

DENIAL = "We are unable to approve Drugex because it is considered experimental or investigational."
SUMMARY = "The patient has requested coverage for Drugex. She has failed methotrexate since 3/4/2022."


def hit(cid, text, source_type="pubmed", criterion_id=None) -> Hit:
    return Hit(
        chunk_id=cid,
        text=text,
        header="h",
        source_type=source_type,
        doc_id=cid,
        criterion_id=criterion_id,
        url="u",
        score=0.5,
        dense_rank=1,
        sparse_rank=None,
    )


class FakeRetriever:
    def __init__(self, policies=()):
        self.policies = list(policies)

    def search(self, query, *, source_types=None, k=8):
        if source_types == ["coverage_policy"]:
            return self.policies
        return [hit("e1", "Randomized trials show Drugex reduces flares in adults who failed methotrexate.")]

    def won_cases(self, case_facts, *, k=3, exclude_keys=frozenset()):
        return [hit("W-1", "The reviewer found Drugex appropriate after methotrexate failure.", "won_case")]


class ScriptedLLM:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.prompts = []
        self.schemas = []

    def structured(self, messages, schema, json_schema=None):
        self.prompts.append(messages)
        self.schemas.append(json_schema)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def good_letter(extra_claims=()) -> AppealLetter:
    return AppealLetter(
        paragraphs=[
            Paragraph(
                claims=[
                    Claim(
                        text="The patient has failed methotrexate.",
                        evidence_ids=["R2"],
                        quotes=[Quote(evidence_id="R2", quote="She has failed methotrexate")],
                    ),
                    Claim(
                        text="Trials show Drugex reduces flares after methotrexate failure.",
                        evidence_ids=["E1"],
                        quotes=[Quote(evidence_id="E1", quote="Drugex reduces flares in adults")],
                    ),
                    *extra_claims,
                ]
            )
        ]
    )


def bad_letter() -> AppealLetter:
    return AppealLetter(
        paragraphs=[
            Paragraph(
                claims=[
                    Claim(
                        text="She failed it 5 times.",
                        evidence_ids=["R2"],
                        quotes=[Quote(evidence_id="R2", quote="invented quote text here")],
                    ),
                ]
            )
        ]
    )


def test_passing_first_draft():
    llm = ScriptedLLM(good_letter())
    result = run_appeal(DENIAL, SUMMARY, Deps(llm=llm, retriever=FakeRetriever()))
    assert result.verification.passed
    assert result.drafts == 1
    assert "[R2]" in result.letter_text and "[E1]" in result.letter_text
    assert {c.evidence_id for c in result.citations} == {"R2", "E1"}
    assert result.review_type == "experimental"


def test_failed_draft_is_retried_once_with_the_problems():
    llm = ScriptedLLM(bad_letter(), good_letter())
    result = run_appeal(DENIAL, SUMMARY, Deps(llm=llm, retriever=FakeRetriever()))
    assert result.verification.passed
    assert result.drafts == 2
    retry_prompt = llm.prompts[1][-1]["content"]
    assert "quote is not in R2" in retry_prompt


def test_two_failures_return_unverified_with_problems_shown():
    llm = ScriptedLLM(bad_letter(), bad_letter())
    result = run_appeal(DENIAL, SUMMARY, Deps(llm=llm, retriever=FakeRetriever()))
    assert result.verification.passed is False
    assert result.verification.problems
    assert result.drafts == 2


def test_invalid_model_output_counts_as_a_failed_draft():
    llm = ScriptedLLM(DraftError("model returned invalid JSON"), good_letter())
    result = run_appeal(DENIAL, SUMMARY, Deps(llm=llm, retriever=FakeRetriever()))
    assert result.verification.passed
    assert result.drafts == 2


def test_two_invalid_outputs_give_a_clear_error():
    llm = ScriptedLLM(DraftError("truncated"), DraftError("truncated"))
    result = run_appeal(DENIAL, SUMMARY, Deps(llm=llm, retriever=FakeRetriever()))
    assert result.letter is None
    assert result.verification.passed is False
    assert "could not produce a valid letter" in result.error


def test_no_matching_policy_is_listed_as_unresolved_and_coverage_is_not_applicable():
    result = run_appeal(DENIAL, SUMMARY, Deps(llm=ScriptedLLM(good_letter()), retriever=FakeRetriever()))
    assert result.verification.criteria_required == []
    assert any("No coverage policy" in u for u in result.unresolved)


def test_policy_criteria_are_required_and_unsupported_ones_unresolved():
    policies = [
        hit("c1", "Covered after failure of methotrexate.", "coverage_policy", "NCD_9_C1"),
        hit("c2", "Covered only for patients over 65.", "coverage_policy", "NCD_9_C2"),
    ]
    criterion_claim = Claim(
        text="Coverage applies after methotrexate failure, which she has.",
        evidence_ids=["P1", "R2"],
        quotes=[Quote(evidence_id="P1", quote="Covered after failure of methotrexate")],
        criterion_ids=["NCD_9_C1"],
    )
    llm = ScriptedLLM(good_letter([criterion_claim]), good_letter([criterion_claim]))
    result = run_appeal(DENIAL, SUMMARY, Deps(llm=llm, retriever=FakeRetriever(policies)))
    assert result.verification.criteria_required == ["NCD_9_C1", "NCD_9_C2"]
    assert result.verification.criteria_covered == ["NCD_9_C1"]
    assert any("NCD_9_C2" in u for u in result.unresolved)


def test_prompt_lists_every_evidence_id():
    llm = ScriptedLLM(good_letter())
    run_appeal(DENIAL, SUMMARY, Deps(llm=llm, retriever=FakeRetriever()))
    prompt = "\n".join(m["content"] for m in llm.prompts[0])
    for ev in ("[R1]", "[R2]", "[E1]", "[W1]"):
        assert ev in prompt


def test_draft_sends_a_schema_that_allows_only_the_evidence_ids_in_the_prompt():
    llm = ScriptedLLM(good_letter())
    run_appeal(DENIAL, SUMMARY, Deps(llm=llm, retriever=FakeRetriever()))
    allowed = llm.schemas[0]["$defs"]["Claim"]["properties"]["evidence_ids"]["items"]["enum"]
    assert "E1" in allowed and "R2" in allowed and "E2" not in allowed


HICRIC_POLICY = "Drugex is covered for adults with moderate disease after failure of methotrexate."


def test_policy_text_without_criterion_ids_is_cited_as_p_evidence():
    """HICRIC policies have no criterion ids; they still reach the letter as P evidence, unchecked as criteria."""
    policies = [hit(f"hicric-{i}", f"{HICRIC_POLICY} Section {i}.", "coverage_policy") for i in range(5)]
    claim = Claim(
        text="The plan's policy covers Drugex after methotrexate failure.",
        evidence_ids=["P1"],
        quotes=[Quote(evidence_id="P1", quote="covered for adults with moderate disease")],
    )
    llm = ScriptedLLM(good_letter([claim]))
    result = run_appeal(DENIAL, SUMMARY, Deps(llm=llm, retriever=FakeRetriever(policies)))
    user = llm.prompts[0][1]["content"]
    assert f"[P1] {HICRIC_POLICY} Section 0." in user
    assert "[P3]" in user and "[P4]" not in user  # at most 3 policy passages
    assert "P1" in llm.schemas[0]["$defs"]["Claim"]["properties"]["evidence_ids"]["items"]["enum"]
    assert result.verification.passed, result.verification.problems
    assert result.verification.criteria_required == []
