from appealai.agent.budget import MAX_ITEM_CHARS, PROMPT_CHARS, Budget, trim
from appealai.agent.graph import Deps, run_appeal
from appealai.agent.llm import DraftError
from tests.test_graph import DENIAL, SUMMARY, FakeRetriever, ScriptedLLM, hit


def test_prompt_budget_leaves_room_for_the_answer_in_an_8k_context():
    # (8192 context - 3072 output tokens) at 3.5 characters per token
    assert PROMPT_CHARS == 17_920


def test_trim_keeps_whole_sentences_as_an_exact_prefix():
    text = "First sentence here. " * 100
    out = trim(text, 100)
    assert text.startswith(out) and len(out) <= 100 and out.endswith(".")


def test_trim_cuts_at_a_word_when_one_sentence_is_too_long():
    text = "word " * 1000
    out = trim(text, 50)
    assert text.startswith(out) and len(out) <= 50 and not out.endswith(" ")


def test_trim_leaves_short_text_alone():
    assert trim("Short text.", 100) == "Short text."


def test_budget_takes_items_until_full():
    b = Budget(used=PROMPT_CHARS - 200)  # each item also costs ITEM_OVERHEAD (40)
    assert b.take("x" * 40) is True  # 80 used, 120 left
    assert b.take("x" * 100) is False  # would need 140
    assert b.take("x" * 10) is True  # 50 used, 70 left


class HugeRetriever(FakeRetriever):
    """Every hit is far longer than a chunk should be, as some regulation chunks are."""

    def search(self, query, *, source_types=None, k=8):
        if source_types == ["coverage_policy"]:
            return self.policies
        return [hit(f"e{i}", f"Drugex evidence sentence {i}. " + "filler words " * 2000) for i in range(k)]

    def won_cases(self, case_facts, *, k=3, exclude_keys=frozenset()):
        return [hit(f"W-{i}", "Won case facts. " * 600, "won_case") for i in range(k)]


def test_graph_prompt_fits_the_budget_even_with_huge_evidence():
    llm = ScriptedLLM(DraftError("stop"), DraftError("stop"))
    run_appeal(DENIAL, SUMMARY, Deps(llm=llm, retriever=HugeRetriever()))
    messages = llm.prompts[0]
    assert sum(len(m["content"]) for m in messages) <= PROMPT_CHARS
    user = messages[1]["content"]
    assert "[E1]" in user and "[W1]" in user
    assert all(len(line) <= MAX_ITEM_CHARS + 40 for line in user.splitlines())


def test_case_summary_appears_once_in_the_prompt():
    llm = ScriptedLLM(DraftError("stop"), DraftError("stop"))
    run_appeal(DENIAL, SUMMARY, Deps(llm=llm, retriever=FakeRetriever()))
    user = llm.prompts[0][1]["content"]
    assert user.count("She has failed methotrexate since 3/4/2022.") == 1
