import pytest

from appealai.agent import prompts
from appealai.agent.graph import Deps
from appealai.ingest.findings_splitter import find_leaks
from appealai.synth.pairs import build_pair, select_pool
from tests.test_demo_denials import record
from tests.test_graph import FakeRetriever, ScriptedLLM, hit


def case(key: str, year: int = 2018, **changes):
    base = dict(key=key, reference_id=key, report_year=year, overturned=True, thin_facts=False)
    return record().model_copy(update=base | changes)


def test_pool_keeps_full_overturns_with_enough_facts_and_puts_2015_to_2020_first():
    records = [
        case("A", 2016),
        case("B", 2004),
        case("C", 2019, partially_overturned=True),
        case("D", 2017, thin_facts=True),
        case("E", 2018, overturned=False),
        case("F", 2020),
    ]
    pool = select_pool(records, seed=0)
    assert {c.key for c in pool} == {"A", "B", "F"}
    assert pool[-1].key == "B"


class RecordingRetriever(FakeRetriever):
    def __init__(self, own_key: str):
        super().__init__()
        self.own_key = own_key
        self.excluded: list = []

    def won_cases(self, case_facts, *, k=3, exclude_keys=frozenset()):
        self.excluded.append(set(exclude_keys))
        # A retriever that ignored the exclusion would return the case itself.
        return [
            hit(self.own_key, "Its own reasoning.", "won_case"),
            hit("OTHER-1", "Another won case.", "won_case"),
        ]


def deps(retriever) -> Deps:
    return Deps(llm=ScriptedLLM(), retriever=retriever)


def test_a_case_never_sees_itself_as_a_won_appeal():
    r = RecordingRetriever("MN18-1")
    ex = build_pair(case("MN18-1"), deps(r), train_keys={"MN18-1"})
    assert r.excluded == [{"MN18-1"}]
    sources = [e["source"].get("chunk_id") for e in ex.evidence.values() if e["kind"] == "W"]
    assert sources == ["OTHER-1"]


def test_only_training_cases_become_pairs():
    with pytest.raises(ValueError, match="train"):
        build_pair(case("MN22-9", 2022), deps(RecordingRetriever("MN22-9")), train_keys={"MN18-1"})


def test_training_prompt_is_the_serving_prompt_and_the_facts_carry_no_verdict():
    ex = build_pair(case("MN18-1"), deps(RecordingRetriever("MN18-1")), train_keys={"MN18-1"})
    assert ex.messages[0] == {"role": "system", "content": prompts.SYSTEM}
    user = ex.messages[1]["content"]
    assert "custom knee brace" in user
    # Case facts only: the denial letter's sentences state the plan's position, which is known input.
    facts = [
        e["text"]
        for e in ex.evidence.values()
        if e["kind"] == "R" and e["source"].get("from") == "case_summary"
    ]
    assert facts and all(find_leaks(t) == [] for t in facts)
    assert ex.source_reasoning == record().reviewer_reasoning
    assert ex.review_type == "medical_necessity"
