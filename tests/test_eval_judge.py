import pytest
from pydantic import ValidationError

from evals.judge import (
    Coverage,
    KeyPoint,
    KeyPoints,
    Rubric,
    extract_key_points,
    point_recall,
    score_rubric,
)
from tests.test_graph import ScriptedLLM

FACTS = "The patient has severe psoriasis and failed methotrexate."
REASONING = (
    "Methotrexate failed. Guidelines support a biologic. The reviewer also noted an unreported lab result."
)


def test_key_points_see_both_facts_and_reasoning_and_are_returned_in_order():
    pts = KeyPoints(
        points=[KeyPoint(text="Methotrexate failed", reachable=True), KeyPoint(text="Lab", reachable=False)]
    )
    llm = ScriptedLLM(pts)
    assert extract_key_points(llm, FACTS, REASONING) == pts.points
    user = llm.prompts[0][-1]["content"]
    assert FACTS in user and REASONING in user


def test_point_recall_on_all_points_and_on_reachable_points():
    points = [
        KeyPoint(text="a", reachable=True),
        KeyPoint(text="b", reachable=True),
        KeyPoint(text="c", reachable=False),
    ]
    llm = ScriptedLLM(Coverage(covered=[True, False, False]))
    recall = point_recall(llm, points, "letter text")
    assert recall == {
        "all": pytest.approx(1 / 3),
        "reachable": pytest.approx(1 / 2),
        "n_points": 3,
        "n_reachable": 2,
    }
    assert "letter text" in llm.prompts[0][-1]["content"]


def test_point_recall_rejects_a_coverage_list_of_the_wrong_length():
    llm = ScriptedLLM(Coverage(covered=[True]))
    with pytest.raises(ValueError, match="2 points"):
        point_recall(llm, [KeyPoint(text="a", reachable=True)] * 2, "x")


def test_rubric_scores_are_one_to_five():
    with pytest.raises(ValidationError):
        Rubric(addresses_denial=6, persuasive=3, professional_tone=3, cites_correctly=3)
    r = Rubric(addresses_denial=4, persuasive=3, professional_tone=5, cites_correctly=2)
    llm = ScriptedLLM(r)
    assert score_rubric(llm, "not medically necessary", FACTS, "letter") == r
    assert "not medically necessary" in llm.prompts[0][-1]["content"]
