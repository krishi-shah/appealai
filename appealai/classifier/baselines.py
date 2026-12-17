"""Baselines for the classifier report: majority class and TF IDF with logistic regression.

Hyperparameters are chosen on the validation split only. ``--test`` scores the chosen
models on the frozen test split; run it once and keep the report.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline

from appealai.classifier.data import REVIEW_TYPE_LABELS, Task, labels_of, normalize_diagnosis, text_of
from appealai.ingest.splits import CaseRecord, load_split
from evals.classification_metrics import classification_report

C_GRID = (0.25, 1.0, 4.0, 16.0)  # inverse regularization C; passed as alpha = 1/C
MIN_DF = 5


class MajorityBaseline:
    """Predicts the training label distribution for every input."""

    classes_: np.ndarray
    prior_: np.ndarray

    def fit(self, texts: list[str], y: list[Any]) -> MajorityBaseline:
        self.classes_, counts = np.unique(np.asarray(y), return_counts=True)
        self.prior_ = counts / counts.sum()
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return np.tile(self.prior_, (len(texts), 1))


def fit_tfidf_lr(
    texts: list[str], y: list[Any], *, c: float, min_df: int = MIN_DF, balanced: bool = False
) -> Pipeline:
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, sublinear_tf=True),
        LogisticRegression(alpha=1 / c, max_iter=3000, class_weight="balanced" if balanced else None),
    )
    return model.fit(texts, y)


def _score(task: Task, y: list[Any], proba: np.ndarray, classes: np.ndarray) -> float:
    if task == "overturn":
        return float(roc_auc_score(y, proba[:, 1]))
    return float(f1_score(y, classes[proba.argmax(axis=1)], average="macro"))


def select_c(
    train_texts: list[str],
    train_y: list[Any],
    val_texts: list[str],
    val_y: list[Any],
    *,
    task: Task,
    min_df: int = MIN_DF,
) -> tuple[float, dict[float, float]]:
    """Pick C by validation ROC AUC (overturn) or macro F1 (review type)."""
    scores = {}
    for c in C_GRID:
        model = fit_tfidf_lr(train_texts, train_y, c=c, min_df=min_df, balanced=task == "review_type")
        scores[c] = _score(task, val_y, model.predict_proba(val_texts), model.classes_)
    return max(scores, key=lambda c: scores[c]), scores


def _report(
    task: Task, records: list[CaseRecord], proba: np.ndarray, classes: np.ndarray, n_boot: int
) -> dict[str, Any]:
    y = labels_of(records, task)
    years = [r.report_year for r in records]
    if task == "overturn":
        p = proba[:, list(classes).index(1)]
        report = classification_report(y, p, years, n_boot=n_boot)
        report["by_diagnosis"] = classification_report(
            y, p, [normalize_diagnosis(r.diagnosis_category) for r in records], n_boot=0
        )["groups"]
        report["by_review_type"] = classification_report(y, p, [r.review_type for r in records], n_boot=0)[
            "groups"
        ]
        return report
    order = [list(classes).index(label) for label in REVIEW_TYPE_LABELS]
    return classification_report(y, proba[:, order], years, labels=REVIEW_TYPE_LABELS, n_boot=n_boot)


def run(include_test: bool, n_boot: int = 1000) -> dict[str, Any]:
    train, val = load_split("train"), load_split("val")
    test = load_split("test") if include_test else []
    out: dict[str, Any] = {"c_grid": list(C_GRID), "min_df": MIN_DF, "selection": "validation only"}
    for task in ("review_type", "overturn"):
        tx, ty = [text_of(r) for r in train], labels_of(train, task)
        vx, vy = [text_of(r) for r in val], labels_of(val, task)
        best_c, scores = select_c(tx, ty, vx, vy, task=task)
        majority = MajorityBaseline().fit(tx, ty)
        tfidf = fit_tfidf_lr(tx, ty, c=best_c, balanced=task == "review_type")
        section: dict[str, Any] = {
            "best_c": best_c,
            "val_scores_by_c": {str(k): v for k, v in scores.items()},
        }
        splits = {"val": val} | ({"test": test} if include_test else {})
        for split, records in splits.items():
            texts = [text_of(r) for r in records]
            section[split] = {
                "majority": _report(task, records, majority.predict_proba(texts), majority.classes_, n_boot),
                "tfidf_lr": _report(task, records, tfidf.predict_proba(texts), tfidf.classes_, n_boot),
            }
        if task == "overturn" and include_test:
            # Platt scaling fitted on validation, to show how much the base rate drift costs.
            platt = CalibratedClassifierCV(FrozenEstimator(tfidf), method="sigmoid").fit(vx, vy)
            texts = [text_of(r) for r in test]
            section["test"]["tfidf_lr_platt_val"] = _report(
                task, test, platt.predict_proba(texts), platt.classes_, n_boot
            )
        out[task] = section
    return out


def _log_mlflow(result: dict[str, Any]) -> None:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    import mlflow

    mlflow.set_experiment("classifier-baselines")
    with mlflow.start_run(run_name="tfidf-lr"):
        for task in ("review_type", "overturn"):
            mlflow.log_param(f"{task}_best_c", result[task]["best_c"])
            for split in ("val", "test"):
                for model, rep in result[task].get(split, {}).items():
                    for metric in ("macro_f1", "roc_auc", "pr_auc", "brier", "ece"):
                        if rep.get(metric) is not None:
                            mlflow.log_metric(f"{task}.{split}.{model}.{metric}", rep[metric])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also score the frozen test split (run once)")
    parser.add_argument("--out", type=Path, default=Path("reports/classifier_baselines.json"))
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    result = run(args.test, args.n_boot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    _log_mlflow(result)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
