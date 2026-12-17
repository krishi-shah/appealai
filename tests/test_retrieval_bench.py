import pytest

from evals.retrieval_bench import build_queries, pool, recall_at, reciprocal_rank, score
from tests.test_demo_denials import record


def make_record(**update):
    return record().model_copy(update=update)


def _val(i: int, facts: str, review_type: str = "medical_necessity"):
    return make_record(key=f"V{i}", report_year=2021 + i % 2, case_facts=facts, review_type=review_type)


def test_queries_match_the_graph_and_alternate_policy_and_evidence():
    records = [
        _val(
            i,
            f"The patient has requested authorization and coverage for lumbar fusion surgery {i}. More facts.",
        )
        for i in range(6)
    ]
    qs = build_queries(records, n=4, seed=0)
    assert len(qs) == 4
    assert [q.kind for q in qs] == ["policy", "evidence", "policy", "evidence"]
    policy = qs[0]
    assert policy.source_types == ["coverage_policy"]
    assert policy.text.startswith("lumbar fusion surgery")
    assert "coverage_policy" not in qs[1].source_types
    assert build_queries(records, n=4, seed=0) == qs


def test_queries_refuse_cases_outside_validation_years():
    with pytest.raises(ValueError, match="validation"):
        build_queries([make_record(key="T1", report_year=2024, case_facts="x.")], n=1)


def test_pool_keeps_first_seen_order_and_depth():
    runs = {"text": ["a", "b", "c"], "vector": ["c", "d"], "hybrid": ["e", "a"]}
    assert pool(runs, depth=2) == ["a", "b", "c", "d", "e"]


def test_recall_and_reciprocal_rank():
    ranked = ["x", "a", "y", "b", "z", "c"]
    assert recall_at(ranked, {"a", "b", "c"}, 5) == pytest.approx(2 / 3)
    assert reciprocal_rank(ranked, {"b"}) == pytest.approx(1 / 4)
    assert reciprocal_rank(ranked, {"q"}) == 0.0


def test_score_skips_queries_without_relevant_chunks_and_counts_them():
    runs = {"hybrid": {"q1": ["a", "b"], "q2": ["c"]}}
    labels = {"q1": {"b"}, "q2": set()}
    out = score(runs, labels)["hybrid"]
    assert out["queries_scored"] == 1 and out["queries_without_relevant"] == 1
    assert out["mrr"] == pytest.approx(0.5)
    assert out["recall@5"] == pytest.approx(1.0)
