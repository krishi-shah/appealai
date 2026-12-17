"""Run a writer system on an evaluation suite and write reports/results.json and reports/results.md.

Systems: base (no retrieval), base_rag, sft_rag, sft_dpo_rag, teacher_rag. All but teacher_rag use
the model server in APPEALAI_LLM_BASE_URL; which weights it serves is recorded from --model.
Suites: smoke (10 validation cases, for CI) and full (the 300 frozen test cases in
evals/datasets/writer_test.txt). Per case rows, with letter text, stay under data/evals/.

    python -m evals.run_eval --system base_rag --suite smoke --model qwen2.5-1.5b-instruct-q4_k_m
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from appealai.agent.graph import Deps, run_appeal
from appealai.agent.llm import OpenAICompatibleClient
from appealai.agent.prompts import REVIEW_TYPE_TEXT
from appealai.ingest.demo_denials import render_denial
from appealai.ingest.splits import CaseRecord
from appealai.retrieval.search import Hit
from evals.metrics import aggregate, case_row

SYSTEMS = {
    "base": "Base model, no retrieval",
    "base_rag": "Base model with retrieval",
    "sft_rag": "SFT model with retrieval",
    "sft_dpo_rag": "SFT + DPO model with retrieval",
    "teacher_rag": "Teacher model with retrieval (reference)",
}
WRITER_TEST = Path(__file__).parent / "datasets" / "writer_test.txt"
RESULTS_JSON = Path("reports/results.json")
RESULTS_MD = Path("reports/results.md")
ROWS_DIR = Path("data/evals")
TEST_YEARS = range(2023, 2100)
VAL_YEARS = range(2021, 2023)
MIN_PER_REVIEW_TYPE = 15
# Cost estimate assumptions, stated in the report.
LAPTOP_WATTS = 45
USD_PER_KWH = 0.15


def _eligible(records: Sequence[CaseRecord]) -> list[CaseRecord]:
    return sorted((r for r in records if r.overturned and not r.partially_overturned), key=lambda r: r.key)


def freeze_writer_test(records: Sequence[CaseRecord], n: int = 300, seed: int = 0) -> list[str]:
    """Overturned test cases: proportional by review type, with at least MIN_PER_REVIEW_TYPE of each
    (or all there are), and balanced across report years so recent years can be reported alone."""
    if any(r.report_year not in TEST_YEARS for r in records):
        raise ValueError("the writer test set comes from the test split (2023 on) only")
    rng = random.Random(seed)
    by_type: dict[str, list[CaseRecord]] = defaultdict(list)
    for r in _eligible(records):
        by_type[r.review_type].append(r)
    total = sum(len(v) for v in by_type.values())
    quota = {t: min(len(v), max(MIN_PER_REVIEW_TYPE, round(n * len(v) / total))) for t, v in by_type.items()}
    largest = max(quota, key=lambda t: len(by_type[t]))
    quota[largest] += n - sum(quota.values())
    keys: list[str] = []
    for t, cases in sorted(by_type.items()):
        by_year: dict[int, list[CaseRecord]] = defaultdict(list)
        for c in cases:
            by_year[c.report_year].append(c)
        for year_cases in by_year.values():
            rng.shuffle(year_cases)
        # Round robin over years gives each year about the same number of cases.
        years = sorted(by_year, key=lambda y: -len(by_year[y]))
        picked: list[str] = []
        while len(picked) < quota[t]:
            for y in years:
                if by_year[y] and len(picked) < quota[t]:
                    picked.append(by_year[y].pop().key)
        keys += picked
    return sorted(keys)


def smoke_cases(records: Sequence[CaseRecord], n: int = 10, seed: int = 0) -> list[CaseRecord]:
    if any(r.report_year not in VAL_YEARS for r in records):
        raise ValueError("smoke cases come from the validation split (2021 to 2022) only")
    return random.Random(seed).sample(_eligible(records), min(n, len(_eligible(records))))


class NullRetriever:
    """For the no retrieval system: the writer sees only the case."""

    def search(self, query: str, *, source_types: list[str] | None = None, k: int = 8) -> list[Hit]:
        return []

    def won_cases(
        self, case_facts: str, *, k: int = 3, exclude_keys: frozenset[str] = frozenset()
    ) -> list[Hit]:
        return []


def frozen_cases(by_key: dict[str, CaseRecord], keys: Sequence[str], n: int | None) -> list[CaseRecord]:
    """The frozen writer test cases in their frozen order; n takes the first n (a smaller run)."""
    return [by_key[k] for k in keys[:n]]


def run_system(cases: Sequence[CaseRecord], deps: Deps, out: Path | None) -> list[dict[str, Any]]:
    """One row per case, appended to out as each finishes; cases already in out are skipped."""
    done: dict[str, dict[str, Any]] = {}
    if out is not None and out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["key"]] = row
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
    for c in cases:
        if c.key in done:
            continue
        result = run_appeal(render_denial(c, 0).letter, c.case_facts, deps)
        speed = getattr(deps.llm, "last_usage", {}).get("predicted_per_second")
        row = case_row(c.key, result, speed) | {"letter_text": result.letter_text}
        done[c.key] = row
        if out is not None:
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
    return [done[c.key] for c in cases]


def run_judge(
    cases: Sequence[CaseRecord], rows: list[dict[str, Any]], judge: Any, cache: Path
) -> dict[str, Any]:
    from evals.judge import KeyPoint, extract_key_points, point_recall, score_rubric

    points: dict[str, list[KeyPoint]] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            points[d["key"]] = [KeyPoint(**p) for p in d["points"]]
    recalls, reachable, rubric = [], [], defaultdict(list)
    for c, row in zip(cases, rows, strict=True):
        if c.key not in points:
            points[c.key] = extract_key_points(judge, c.case_facts, c.reviewer_reasoning)
            with cache.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": c.key, "points": [p.model_dump() for p in points[c.key]]}) + "\n")
        if not row["letter_text"]:
            recalls.append(0.0)
            continue
        r = point_recall(judge, points[c.key], row["letter_text"])
        if r["all"] is not None:
            recalls.append(float(r["all"]))
        if r["reachable"] is not None:
            reachable.append(float(r["reachable"]))
        scores = score_rubric(judge, REVIEW_TYPE_TEXT[c.review_type], c.case_facts, row["letter_text"])
        for k, v in scores.model_dump().items():
            rubric[k].append(v)

    def mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    return {
        "point_recall_all": mean(recalls),
        "point_recall_reachable": mean(reachable),
        "rubric": {k: mean([float(x) for x in v]) for k, v in rubric.items()},
    }


def _ci(m: dict[str, Any] | None) -> str:
    if m is None:
        return "N/A"
    if "ci" in m:
        return f"{m['value']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"
    return f"{m['value']:.2f}"


def _f(x: float | None, fmt: str = ".2f") -> str:
    return "N/A" if x is None else format(x, fmt)


def render_results(results: dict[str, Any]) -> str:
    out = [
        "# Results",
        "",
        "Written by `evals/run_eval.py`; do not edit by hand. Intervals are 95% bootstrap intervals over cases.",
        "Criteria coverage is N/A because no coverage criteria are loaded (CMS is not used).",
        "",
    ]
    for suite, systems in results.items():
        out += [
            f"## Suite: {suite}",
            "",
            "| System | Model | Cases | Citation validity | Unsupported claims | Criteria coverage "
            "| First draft pass | Pass after retry | Point recall | BERTScore F1 | Judge (mean of 4) "
            "| p50 latency (s) | Tokens/s |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, entry in systems.items():
            m, j = entry["metrics"], entry.get("judge")
            judge_mean = None
            if j and j.get("rubric"):
                vals = [v for v in j["rubric"].values() if v is not None]
                judge_mean = sum(vals) / len(vals) if vals else None
            out.append(
                f"| {name} | {entry['model']} | {m['n_cases']} | {_ci(m['citation_validity'])} "
                f"| {_ci(m['unsupported_claim_rate'])} | {_ci(m['criteria_coverage'])} "
                f"| {_ci(m['first_draft_pass_rate'])} | {_ci(m['verifier_pass_rate'])} "
                f"| {_f(j.get('point_recall_all')) if j else 'not run'} "
                f"| {_ci(m['bertscore_f1']) if m.get('bertscore_f1') else 'not run'} "
                f"| {_f(judge_mean) if j else 'not run'} "
                f"| {_f(m['latency_p50_s'], '.0f')} | {_f(m['tokens_per_second_mean'], '.1f')} |"
            )
        out += [
            "",
            "**Estimated** electricity cost per 1,000 appeals on this laptop (estimate, not a measurement):",
            "",
        ]
        for name, entry in systems.items():
            p50 = entry["metrics"]["latency_p50_s"]
            if p50 is not None:
                usd = p50 * 1000 * LAPTOP_WATTS / 3.6e6 * USD_PER_KWH
                out.append(f"* {name}: about ${usd:.2f}, assuming {LAPTOP_WATTS} W and ${USD_PER_KWH}/kWh")
        out.append("")
    out += [
        'Judge metrics show "not run" until a judge server (Phi-4) is configured. BERTScore (roberta-large, '
        'rescaled, 0 is about unrelated text) shows "not run" unless run with --bertscore.',
        "",
    ]
    return "\n".join(out)


def main() -> None:
    from appealai.agent.runtime import PgRetriever
    from appealai.config import get_settings
    from appealai.ingest.splits import load_split

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--system", choices=list(SYSTEMS), required=True)
    parser.add_argument("--suite", choices=["smoke", "full"], required=True)
    parser.add_argument("--model", required=True, help="the weights being served, recorded in the results")
    parser.add_argument("--freeze", action="store_true", help="write evals/datasets/writer_test.txt and exit")
    parser.add_argument("--cases", type=int, default=None, help="full suite: only the first N frozen cases")
    parser.add_argument(
        "--bertscore", action="store_true", help="also score drafts with BERTScore (needs --group bertscore)"
    )
    args = parser.parse_args()
    settings = get_settings()

    if args.freeze:
        if WRITER_TEST.exists():
            raise SystemExit(f"{WRITER_TEST} already exists; the writer test set is frozen")
        WRITER_TEST.write_text("\n".join(freeze_writer_test(load_split("test"))) + "\n", encoding="utf-8")
        print(f"wrote {WRITER_TEST}")
        return

    if args.suite == "smoke":
        cases = smoke_cases(load_split("val"))
    else:
        by_key = {c.key: c for c in load_split("test")}
        cases = frozen_cases(by_key, WRITER_TEST.read_text(encoding="utf-8").split(), args.cases)

    if args.system == "teacher_rag":
        llm = OpenAICompatibleClient(
            settings.teacher_base_url,
            settings.teacher_model,
            api_key=settings.teacher_api_key.get_secret_value(),
        )
    else:
        llm = OpenAICompatibleClient(settings.llm_base_url, settings.llm_model, temperature=0.0)
    retriever = NullRetriever() if args.system == "base" else PgRetriever(settings)
    rows = run_system(
        cases, Deps(llm=llm, retriever=retriever), ROWS_DIR / args.suite / f"{args.system}.jsonl"
    )

    if args.bertscore:
        from evals.bertscore import add_bertscore, default_scorer

        add_bertscore(rows, {c.key: c.reviewer_reasoning for c in cases}, default_scorer())

    judge_result = None
    if settings.eval_judge_base_url:
        judge = OpenAICompatibleClient(
            settings.eval_judge_base_url,
            settings.eval_judge_model,
            api_key=settings.eval_judge_api_key.get_secret_value(),
            temperature=0.0,
        )
        judge_result = run_judge(cases, rows, judge, ROWS_DIR / args.suite / "key_points.jsonl")

    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
    results.setdefault(args.suite, {})[args.system] = {
        "model": args.model,
        "description": SYSTEMS[args.system],
        "metrics": aggregate(rows),
        "judge": judge_result,
    }
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(results, indent=1), encoding="utf-8")
    RESULTS_MD.write_text(render_results(results), encoding="utf-8")
    print(json.dumps(results[args.suite][args.system]["metrics"], indent=1))


if __name__ == "__main__":
    main()
