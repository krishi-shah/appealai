from evals.bertscore import add_bertscore
from evals.metrics import aggregate
from evals.run_eval import render_results


def row(key, letter, **extra):
    base = {
        "key": key,
        "produced": bool(letter),
        "claims": 2,
        "valid_citation_claims": 1,
        "unsupported_claims": 0,
        "criteria_required": 0,
        "criteria_covered": 0,
        "first_draft_pass": False,
        "passed": False,
        "drafts": 1,
        "latency_s": 10.0,
        "tokens_per_second": 5.0,
        "problem_codes": [],
        "letter_text": letter,
    }
    return base | extra


def test_empty_letters_score_zero_and_are_not_sent_to_the_scorer():
    sent = []

    def scorer(cands, refs):
        sent.extend(zip(cands, refs, strict=True))
        return [0.5 for _ in cands]

    rows = [row("A", "letter a"), row("B", ""), row("C", "letter c")]
    add_bertscore(rows, {"A": "ref a", "B": "ref b", "C": "ref c"}, scorer)
    assert [r["bertscore_f1"] for r in rows] == [0.5, 0.0, 0.5]
    assert sent == [("letter a", "ref a"), ("letter c", "ref c")]


def test_aggregate_reports_bertscore_only_when_every_row_has_it():
    rows = [row("A", "x", bertscore_f1=0.2), row("B", "y", bertscore_f1=0.4)]
    m = aggregate(rows, n_boot=50)
    assert abs(m["bertscore_f1"]["value"] - 0.3) < 1e-9
    assert len(m["bertscore_f1"]["ci"]) == 2
    assert aggregate([row("A", "x")], n_boot=0)["bertscore_f1"] is None


def test_results_table_has_a_bertscore_column():
    def entry(rows):
        return {"model": "m", "metrics": aggregate(rows, n_boot=0), "judge": None}

    md = render_results(
        {"smoke": {"scored": entry([row("A", "x", bertscore_f1=0.25)]), "unscored": entry([row("A", "x")])}}
    )
    assert "BERTScore F1" in md
    scored = next(line for line in md.splitlines() if line.startswith("| scored"))
    unscored = next(line for line in md.splitlines() if line.startswith("| unscored"))
    assert "| 0.25 |" in scored
    assert unscored.count("not run") == 3
