import pytest

from appealai.ingest.imr import ImrCase
from appealai.ingest.splits import SplitsChanged, assign_splits, read_ids, write_splits


def case(key: str, year: int, findings: str | None = None) -> ImrCase:
    return ImrCase(
        key=key,
        reference_id=key,
        report_year=year,
        diagnosis_category="Cancer",
        diagnosis_subcategory="",
        treatment_category="Pharmacy",
        treatment_subcategory="",
        review_type="medical_necessity",
        overturned=True,
        partially_overturned=False,
        age_range="",
        gender="",
        findings=findings or f"The patient has requested drug {key}.",
    )


def test_cases_are_split_by_year():
    s = assign_splits(
        [case("a", 2001), case("b", 2020), case("c", 2021), case("d", 2022), case("e", 2023)], 0
    )
    assert s == {"train": ["a", "b"], "val": ["c", "d"], "test": ["e"], "audit": []}


def test_audit_cases_come_out_of_test_and_do_not_change_between_runs():
    cases = [case(f"k{i}", 2024) for i in range(50)]
    first, second = assign_splits(cases, 10), assign_splits(cases[::-1], 10)
    assert first == second
    assert len(first["audit"]) == 10
    assert not set(first["audit"]) & set(first["test"])
    assert len(first["test"]) == 40


def test_text_seen_in_an_earlier_split_is_dropped_from_later_ones():
    s = assign_splits([case("a", 2019, "The patient has X."), case("b", 2024, "the  patient has x")], 0)
    assert s["train"] == ["a"]
    assert s["test"] == []


def test_cases_without_facts_are_left_out():
    assert assign_splits([case("a", 2019, "Studies support it.")], 0)["train"] == []


def test_edited_split_file_is_rejected(tmp_path):
    write_splits({"train": ["a"], "val": ["b"], "test": ["c"], "audit": []}, tmp_path)
    assert read_ids("test", tmp_path) == ["c"]
    (tmp_path / "test.txt").write_text("c\nd\n")
    with pytest.raises(SplitsChanged):
        read_ids("test", tmp_path)


def test_committed_splits_are_disjoint_and_match_their_lock():
    splits = {n: set(read_ids(n)) for n in ("train", "val", "test", "audit")}
    assert len(splits["audit"]) == 100
    total = sum(len(s) for s in splits.values())
    assert len(set().union(*splits.values())) == total
    assert total > 40_000
