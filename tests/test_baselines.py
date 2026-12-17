import numpy as np

from appealai.classifier.baselines import C_GRID, MajorityBaseline, fit_tfidf_lr, select_c
from appealai.classifier.data import normalize_diagnosis


def test_2026_diagnosis_names_map_to_the_older_names():
    assert normalize_diagnosis("Endo/Metabolic") == "Endocrine/Metabolic"
    assert normalize_diagnosis("Musculoskeletal") == "Orth/Musculoskeletal"
    assert normalize_diagnosis("Mental Behav Neur") == "Mental Disorder"
    assert normalize_diagnosis("Cancer") == "Cancer"


def test_majority_baseline_predicts_the_training_prior():
    m = MajorityBaseline().fit(["a", "b", "c", "d"], [1, 1, 1, 0])
    assert np.allclose(m.predict_proba(["x", "y"])[:, 1], 0.75)
    multi = MajorityBaseline().fit(["a", "b", "c"], ["x", "x", "y"])
    assert list(multi.classes_) == ["x", "y"]
    assert np.allclose(multi.predict_proba(["z"]), [[2 / 3, 1 / 3]])


TRAIN = ["knee surgery denied pain"] * 20 + ["drug trial experimental cancer"] * 20
Y = [0] * 20 + [1] * 20


def test_tfidf_lr_learns_separable_text():
    m = fit_tfidf_lr(TRAIN, Y, c=1.0, min_df=1)
    p = m.predict_proba(["experimental cancer drug", "knee pain"])[:, 1]
    assert p[0] > 0.5 > p[1]


def test_select_c_scores_every_grid_value_on_validation_only():
    val_texts, val_y = ["cancer experimental", "knee surgery"], [1, 0]
    best_c, scores = select_c(TRAIN, Y, val_texts, val_y, task="overturn", min_df=1)
    assert set(scores) == set(C_GRID)
    assert best_c in C_GRID and scores[best_c] == max(scores.values())
