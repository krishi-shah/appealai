import pytest

from evals.check_thresholds import GATED, check


def results(citation=0.6, first_pass=0.2):
    return {
        "smoke": {
            "base_rag": {
                "metrics": {
                    "citation_validity": {"value": citation},
                    "first_draft_pass_rate": {"value": first_pass},
                }
            }
        }
    }


THRESHOLDS = {"suite": "smoke", "system": "base_rag", "citation_validity": 0.5, "first_draft_pass_rate": 0.1}


def test_gate_watches_citation_validity_and_first_draft_pass_rate():
    assert set(GATED) == {"citation_validity", "first_draft_pass_rate"}


def test_results_at_or_above_every_threshold_pass():
    assert check(results(), THRESHOLDS) == []
    assert check(results(0.5, 0.1), THRESHOLDS) == []


def test_a_drop_below_a_threshold_fails_and_names_the_metric():
    failures = check(results(citation=0.3), THRESHOLDS)
    assert len(failures) == 1 and "citation_validity" in failures[0] and "0.30" in failures[0]


def test_a_missing_system_or_metric_fails_rather_than_passing_silently():
    assert check({}, THRESHOLDS)
    broken = results()
    broken["smoke"]["base_rag"]["metrics"]["citation_validity"] = None
    assert any("citation_validity" in f for f in check(broken, THRESHOLDS))


def test_thresholds_file_is_valid():
    import yaml

    from evals.check_thresholds import THRESHOLDS_FILE

    t = yaml.safe_load(THRESHOLDS_FILE.read_text())
    for metric in GATED:
        assert 0.0 <= t[metric] <= 1.0
    with pytest.raises(KeyError):
        t["not_a_metric"]
