import numpy as np
import pytest

from evals.classification_metrics import classification_report, reliability_bins

Y = [0, 0, 1, 1]
P = [0.1, 0.4, 0.35, 0.8]


def test_binary_metrics_match_hand_computed_values():
    r = classification_report(Y, P, n_boot=0)
    assert r["roc_auc"] == pytest.approx(0.75)
    # ranked 0.8(+) 0.4(-) 0.35(+) 0.1(-): AP = 1*0.5 + (2/3)*0.5
    assert r["pr_auc"] == pytest.approx(5 / 6)
    assert r["brier"] == pytest.approx((0.01 + 0.16 + 0.4225 + 0.04) / 4)
    # threshold 0.5 predicts [0,0,0,1]: F1 class 0 = 0.8, class 1 = 2/3
    assert r["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert r["accuracy"] == pytest.approx(0.75)
    assert r["n"] == 4 and r["positive_rate"] == pytest.approx(0.5)


def test_multiclass_macro_f1_and_per_class_support():
    labels = ["a", "b", "c"]
    y = ["a", "b", "c", "a"]
    proba = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.5, 0.2, 0.3], [0.6, 0.3, 0.1]])
    r = classification_report(y, proba, labels=labels, n_boot=0)
    # predictions a b a a: a P=2/3 R=1 F1=0.8; b F1=1; c F1=0
    assert r["macro_f1"] == pytest.approx((0.8 + 1 + 0) / 3)
    assert r["per_class"]["c"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1}
    assert r["per_class"]["a"]["support"] == 2


def test_bootstrap_interval_is_seeded_and_contains_the_point():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    a = classification_report(y, p, n_boot=200, seed=7)
    b = classification_report(y, p, n_boot=200, seed=7)
    lo, hi = a["ci"]["roc_auc"]
    assert lo <= a["roc_auc"] <= hi
    assert a["ci"] == b["ci"]


def test_groups_give_one_report_per_group_with_support():
    r = classification_report(
        [0, 1, 0, 1, 1], [0.2, 0.9, 0.3, 0.6, 0.4], groups=["x", "x", "y", "y", "y"], n_boot=0
    )
    assert set(r["groups"]) == {"x", "y"}
    assert r["groups"]["y"]["n"] == 3
    assert r["groups"]["x"]["roc_auc"] == pytest.approx(1.0)


def test_single_class_group_reports_auc_as_none_not_a_crash():
    r = classification_report([1, 1], [0.7, 0.8], n_boot=0)
    assert r["roc_auc"] is None and r["pr_auc"] is None


def test_reliability_bins_cover_every_sample():
    bins = reliability_bins([0, 1, 1, 0, 1], [0.05, 0.95, 0.55, 0.5, 1.0], n_bins=10)
    assert sum(b["n"] for b in bins) == 5
    top = bins[-1]
    assert top["n"] == 2 and top["frac_positive"] == 1.0
