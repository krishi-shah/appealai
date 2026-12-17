"""Classification metrics with bootstrap intervals, for the review type classifier and the outcome predictor.

Binary reports take a 1-D array of positive class probabilities; multiclass reports take a
2-D array of class probabilities whose columns follow ``labels``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

THRESHOLD = 0.5


def reliability_bins(
    y: Sequence[int] | np.ndarray, p: Sequence[float] | np.ndarray, n_bins: int = 10
) -> list[dict[str, Any]]:
    """Equal width probability bins; the last bin includes 1.0."""
    y_arr, p_arr = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    idx = np.minimum((p_arr * n_bins).astype(int), n_bins - 1)
    bins = []
    for b in range(n_bins):
        mask = idx == b
        n = int(mask.sum())
        bins.append(
            {
                "lo": b / n_bins,
                "hi": (b + 1) / n_bins,
                "n": n,
                "mean_p": float(p_arr[mask].mean()) if n else None,
                "frac_positive": float(y_arr[mask].mean()) if n else None,
            }
        )
    return bins


def _ece(bins: list[dict[str, Any]], n: int) -> float:
    return float(sum(b["n"] / n * abs(b["mean_p"] - b["frac_positive"]) for b in bins if b["n"]))


def _binary_point(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    pred = (p >= THRESHOLD).astype(int)
    both = len(np.unique(y)) == 2
    return {
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "brier": float(brier_score_loss(y, p, labels=[0, 1])),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
    }


def _multi_point(y: np.ndarray, proba: np.ndarray, labels: list[str]) -> dict[str, Any]:
    pred = np.asarray(labels)[proba.argmax(axis=1)]
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
    }


def _bootstrap(
    point_fn: Any, arrays: tuple[np.ndarray, ...], n_boot: int, seed: int
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    samples: dict[str, list[float]] = {}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        for key, value in point_fn(*(a[i] for a in arrays)).items():
            if value is not None:
                samples.setdefault(key, []).append(value)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in samples.items()}


def classification_report(
    y: Sequence[Any] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    groups: Sequence[Any] | None = None,
    *,
    labels: list[str] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    n_bins: int = 10,
) -> dict[str, Any]:
    y_arr, p_arr = np.asarray(y), np.asarray(p, dtype=float)
    multiclass = p_arr.ndim == 2
    if multiclass:
        if labels is None:
            raise ValueError("labels are required for multiclass probabilities")
        report = _multi_point(y_arr, p_arr, labels)
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_arr, np.asarray(labels)[p_arr.argmax(axis=1)], labels=labels, average=None, zero_division=0
        )
        report["per_class"] = {
            label: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i, label in enumerate(labels)
        }
        point_fn = lambda yy, pp: _multi_point(yy, pp, labels)  # noqa: E731
    else:
        y_arr = y_arr.astype(int)
        report = _binary_point(y_arr, p_arr)
        report["positive_rate"] = float(y_arr.mean())
        report["mean_p"] = float(p_arr.mean())
        bins = reliability_bins(y_arr, p_arr, n_bins)
        report["reliability"] = bins
        report["ece"] = _ece(bins, len(y_arr))
        point_fn = _binary_point
    report["n"] = len(y_arr)
    if n_boot:
        report["ci"] = _bootstrap(point_fn, (y_arr, p_arr), n_boot, seed)
    if groups is not None:
        g_arr = np.asarray(groups)
        report["groups"] = {
            str(g): classification_report(
                y_arr[g_arr == g], p_arr[g_arr == g], labels=labels, n_boot=0, n_bins=n_bins
            )
            for g in sorted(set(g_arr.tolist()), key=str)
        }
    return report
