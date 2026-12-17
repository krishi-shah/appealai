"""Writer training examples built from real overturned IMR cases.

Each example holds the exact prompt the served writer would get for that case (a synthetic denial
letter from the case facts, the same retrieval and the same prompt functions), plus the reviewer's
reasoning, which the teacher model later rewrites into a cited letter. The case never sees itself,
or a near copy, among the won appeals.

    python -m appealai.synth.pairs --limit 100 --out data/synth/pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from appealai.agent import prompts
from appealai.agent.graph import Deps, prepare_evidence
from appealai.ingest.demo_denials import render_denial
from appealai.ingest.splits import CaseRecord

PREFERRED_YEARS = range(2015, 2021)


class WriterExample(BaseModel):
    key: str
    report_year: int
    review_type: str
    messages: list[dict[str, str]]
    evidence: dict[str, dict[str, Any]]
    required_criteria: list[str]
    source_reasoning: str


def select_pool(records: Sequence[CaseRecord], seed: int = 0) -> list[CaseRecord]:
    """Full overturns with enough facts to argue from; 2015 to 2020 first, as they read most like today's."""
    keep = [r for r in records if r.overturned and not r.partially_overturned and not r.thin_facts]
    rng = random.Random(seed)
    recent = sorted((r for r in keep if r.report_year in PREFERRED_YEARS), key=lambda r: r.key)
    older = sorted((r for r in keep if r.report_year not in PREFERRED_YEARS), key=lambda r: r.key)
    rng.shuffle(recent)
    rng.shuffle(older)
    return recent + older


def build_pair(case: CaseRecord, deps: Deps, train_keys: set[str], seed: int = 0) -> WriterExample:
    if case.key not in train_keys:
        raise ValueError(f"{case.key} is not in the train split; only training cases become writer examples")
    denial = render_denial(case, seed)
    state = prepare_evidence(
        denial.letter, case.case_facts, case.review_type, deps, exclude_keys=frozenset({case.key})
    )
    store = state["store"]
    criteria = list(state["criteria"])
    return WriterExample(
        key=case.key,
        report_year=case.report_year,
        review_type=case.review_type,
        messages=prompts.draft_messages(case.review_type, store, criteria),
        evidence={k: v.model_dump() for k, v in store.items.items()},
        required_criteria=criteria,
        source_reasoning=case.reviewer_reasoning,
    )


def main() -> None:
    from appealai.agent.runtime import build_deps
    from appealai.config import get_settings
    from appealai.ingest.splits import load_split

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("data/synth/pairs.jsonl"))
    args = parser.parse_args()

    train = load_split("train")
    train_keys = {c.key for c in train}
    deps = build_deps(get_settings())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {json.loads(line)["key"] for line in args.out.read_text(encoding="utf-8").splitlines() if line}
    todo = [c for c in select_pool(train) if c.key not in done][: max(0, args.limit - len(done))]
    with args.out.open("a", encoding="utf-8") as f:
        for i, case in enumerate(todo, 1):
            f.write(build_pair(case, deps, train_keys).model_dump_json() + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"{len(done) + i} examples")
    print(f"{len(done) + len(todo)} examples in {args.out}")


if __name__ == "__main__":
    main()
