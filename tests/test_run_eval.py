import json
from collections import Counter

import pytest

from appealai.agent.graph import Deps
from evals.run_eval import (
    MIN_PER_REVIEW_TYPE,
    NullRetriever,
    freeze_writer_test,
    render_results,
    run_system,
    smoke_cases,
)
from tests.test_demo_denials import record
from tests.test_graph import FakeRetriever, ScriptedLLM, good_letter


def case(key, year=2024, review_type="medical_necessity", overturned=True, partial=False):
    return record().model_copy(
        update=dict(
            key=key,
            report_year=year,
            review_type=review_type,
            overturned=overturned,
            partially_overturned=partial,
        )
    )


def test_writer_test_set_is_overturned_test_cases_with_every_review_type_represented():
    records = (
        [case(f"MN{i}", 2023 + i % 4) for i in range(400)]
        + [case(f"EX{i}", 2024, "experimental") for i in range(60)]
        + [case(f"UC{i}", 2025, "urgent_care") for i in range(5)]
        + [case(f"UP{i}", 2024, overturned=False) for i in range(50)]
        + [case(f"PA{i}", 2024, partial=True) for i in range(50)]
    )
    keys = freeze_writer_test(records, n=100, seed=0)
    assert len(keys) == 100 and len(set(keys)) == 100
    assert not any(k.startswith(("UP", "PA")) for k in keys)
    types = Counter(k[:2] for k in keys)
    assert types["UC"] == 5  # all of them: fewer than the minimum exist
    assert types["EX"] >= MIN_PER_REVIEW_TYPE
    assert freeze_writer_test(records, n=100, seed=0) == keys


def test_writer_test_set_refuses_cases_outside_the_test_years():
    with pytest.raises(ValueError, match="test"):
        freeze_writer_test([case("X", 2020)], n=1)


def test_smoke_cases_come_from_validation_only():
    records = [case(f"V{i}", 2021 + i % 2) for i in range(30)]
    assert len(smoke_cases(records, n=10)) == 10
    with pytest.raises(ValueError, match="validation"):
        smoke_cases([case("T", 2024)], n=1)


class CountingLLM(ScriptedLLM):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.last_usage = {"predicted_per_second": 9.5}

    def structured(self, messages, schema, json_schema=None):
        self.calls += 1
        self.prompts.append(messages)
        return good_letter()


def test_run_system_writes_one_row_per_case_and_resumes(tmp_path):
    llm = CountingLLM()
    deps = Deps(llm=llm, retriever=FakeRetriever())
    out = tmp_path / "rows.jsonl"
    cases = [case("A", 2021), case("B", 2022)]
    rows = run_system(cases, deps, out)
    assert [r["key"] for r in rows] == ["A", "B"]
    calls = llm.calls
    assert calls >= 2
    assert rows[0]["tokens_per_second"] == 9.5
    rows = run_system(cases, deps, out)
    assert llm.calls == calls and len(rows) == 2
    assert len(out.read_text().splitlines()) == 2
    assert "letter_text" in json.loads(out.read_text().splitlines()[0])


def test_the_no_retrieval_system_sees_only_the_case():
    llm = CountingLLM()
    run_appeal_rows = run_system([case("A", 2021)], Deps(llm=llm, retriever=NullRetriever()), None)
    user = llm.prompts[0][1]["content"]
    assert "[R1]" in user and "[P1]" not in user and "[E1]" not in user and "[W1]" not in user
    assert run_appeal_rows[0]["claims"] >= 1


def test_results_table_shows_intervals_na_coverage_and_a_labelled_cost_estimate():
    agg = {
        "n_cases": 10,
        "letters_produced": 1.0,
        "citation_validity": {"value": 0.8, "ci": [0.7, 0.9]},
        "unsupported_claim_rate": {"value": 0.1, "ci": [0.05, 0.2]},
        "criteria_coverage": None,
        "first_draft_pass_rate": {"value": 0.3, "ci": [0.1, 0.6]},
        "verifier_pass_rate": {"value": 0.5, "ci": [0.2, 0.8]},
        "latency_p50_s": 180.0,
        "latency_p95_s": 240.0,
        "tokens_per_second_mean": 10.0,
        "problem_codes": {},
    }
    md = render_results({"smoke": {"base_rag": {"model": "qwen2.5-1.5b", "metrics": agg, "judge": None}}})
    assert "| base_rag |" in md
    assert "0.80 [0.70, 0.90]" in md
    assert "N/A" in md
    assert "estimate" in md.lower()
    assert "not run" in md.lower()


def test_full_suite_can_take_the_first_cases_of_the_frozen_list_in_order():
    from evals.run_eval import frozen_cases

    by_key = {k: record().model_copy(update={"key": k}) for k in ("A", "B", "C", "D")}
    assert [c.key for c in frozen_cases(by_key, ["C", "A", "D", "B"], None)] == ["C", "A", "D", "B"]
    assert [c.key for c in frozen_cases(by_key, ["C", "A", "D", "B"], 2)] == ["C", "A"]
