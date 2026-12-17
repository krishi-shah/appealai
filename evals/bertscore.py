"""BERTScore of each draft against the held out reviewer reasoning (spec section 6).

Needs PyTorch, so it lives in the optional `bertscore` dependency group and runs only with
`run_eval.py --bertscore`. The model is bert-score's English default (roberta-large), with scores rescaled
against its published baseline, so 0 is roughly unrelated text. Texts past 512 tokens are truncated.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

Scorer = Callable[[list[str], list[str]], list[float]]


def default_scorer() -> Scorer:
    from bert_score import BERTScorer  # optional dependency: uv sync --group bertscore

    scorer = BERTScorer(lang="en", rescale_with_baseline=True)

    def score(cands: list[str], refs: list[str]) -> list[float]:
        _, _, f1 = scorer.score(cands, refs, batch_size=8)
        return [float(x) for x in f1]

    return score


def add_bertscore(rows: Sequence[dict[str, Any]], references: Mapping[str, str], scorer: Scorer) -> None:
    """Set bertscore_f1 on every row. A case with no letter scores 0, as it does for point recall."""
    todo = [r for r in rows if r["letter_text"]]
    scores = scorer([r["letter_text"] for r in todo], [references[r["key"]] for r in todo]) if todo else []
    for r in rows:
        r["bertscore_f1"] = 0.0
    for r, s in zip(todo, scores, strict=True):
        r["bertscore_f1"] = s
