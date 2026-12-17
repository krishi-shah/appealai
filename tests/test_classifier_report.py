from evals.classifier_report import render


def _rep(**kw):
    base = {"n": 10, "macro_f1": 0.5, "accuracy": 0.6, "ci": {"macro_f1": [0.4, 0.6]}}
    return base | kw


def test_render_shows_every_model_with_intervals_and_says_where_c_came_from():
    result = {
        "selection": "validation only",
        "review_type": {
            "best_c": 4.0,
            "val": {"majority": _rep(per_class={}), "tfidf_lr": _rep(macro_f1=0.7, per_class={})},
        },
        "overturn": {
            "best_c": 1.0,
            "val": {
                "majority": _rep(roc_auc=0.5, pr_auc=0.6, brier=0.25, ece=0.1, positive_rate=0.6),
                "tfidf_lr": _rep(
                    roc_auc=0.71, pr_auc=0.8, brier=0.2, ece=0.05, positive_rate=0.6, mean_p=0.5
                ),
            },
        },
    }
    md = render(result)
    assert "chosen on validation only" in md
    assert "| tfidf_lr | 0.700 [0.400, 0.600]" in md
    assert "0.710" in md
    assert "Test split: not scored" in md
