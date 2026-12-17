"""Retrieval benchmark: text, vector and hybrid search on queries built from validation cases.

Steps:
  pool   build ~100 queries exactly as the agent graph does, run every mode, and write a
         labeling sheet of the pooled top 10 so labels do not favor one method (gate G4).
  score  read the labeled sheet and report recall@5, hit@5 and MRR@10 per mode.

The sheet holds IMR derived text, so it stays under data/ until the IMR terms are cleared.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from appealai.agent.graph import EVIDENCE_SOURCES, evidence_query, policy_query
from appealai.ingest.splits import CaseRecord
from appealai.retrieval.search import Mode

Kind = Literal["policy", "evidence"]
MODES: tuple[Mode, ...] = ("sparse", "dense", "hybrid")  # full text, vector, fused
DEPTH = 10
VAL_YEARS = range(2021, 2023)
SHEET = Path("data/retrieval/labels.csv")
RUNS = Path("data/retrieval/runs.json")


class BenchQuery(BaseModel):
    id: str
    case_key: str
    kind: Kind
    text: str
    source_types: list[str]


def build_queries(records: Sequence[CaseRecord], n: int = 100, seed: int = 0) -> list[BenchQuery]:
    """Sample n validation cases; even positions get the policy query, odd ones the evidence query."""
    if any(r.report_year not in VAL_YEARS for r in records):
        raise ValueError("benchmark queries come from validation cases (2021 to 2022) only")
    chosen = random.Random(seed).sample(sorted(records, key=lambda r: r.key), min(n, len(records)))
    queries = []
    for i, r in enumerate(chosen):
        base = policy_query(r.case_facts)
        if i % 2 == 0:
            queries.append(
                BenchQuery(
                    id=f"q{i:03d}", case_key=r.key, kind="policy", text=base, source_types=["coverage_policy"]
                )
            )
        else:
            queries.append(
                BenchQuery(
                    id=f"q{i:03d}",
                    case_key=r.key,
                    kind="evidence",
                    text=evidence_query(base, r.review_type),
                    source_types=list(EVIDENCE_SOURCES),
                )
            )
    return queries


def pool(runs: dict[str, list[str]], depth: int = DEPTH) -> list[str]:
    seen: dict[str, None] = {}
    for ranked in runs.values():
        for chunk_id in ranked[:depth]:
            seen.setdefault(chunk_id, None)
    return list(seen)


def recall_at(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return len(relevant & set(ranked[:k])) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], depth: int = DEPTH) -> float:
    for i, chunk_id in enumerate(ranked[:depth], start=1):
        if chunk_id in relevant:
            return 1 / i
    return 0.0


def score(runs: dict[str, dict[str, list[str]]], labels: dict[str, set[str]]) -> dict[str, dict[str, Any]]:
    out = {}
    for mode, by_query in runs.items():
        scored = [q for q in by_query if labels.get(q)]
        n = len(scored)
        out[mode] = {
            "queries_scored": n,
            "queries_without_relevant": len(by_query) - n,
            "recall@5": sum(recall_at(by_query[q], labels[q], 5) for q in scored) / n if n else None,
            "hit@5": sum(bool(labels[q] & set(by_query[q][:5])) for q in scored) / n if n else None,
            "mrr": sum(reciprocal_rank(by_query[q], labels[q]) for q in scored) / n if n else None,
        }
    return out


def run_pool(n: int, seed: int) -> None:
    import psycopg

    from appealai.config import get_settings
    from appealai.ingest.splits import load_split
    from appealai.retrieval.embed import Embedder
    from appealai.retrieval.search import search_chunks

    settings = get_settings()
    val = {r.key: r for r in load_split("val")}
    queries = build_queries(list(val.values()), n=n, seed=seed)
    embedder = Embedder(settings.embedding_model)
    runs: dict[str, dict[str, list[str]]] = {m: {} for m in MODES}
    texts: dict[str, tuple[str, str]] = {}
    with psycopg.connect(settings.database_url) as conn:
        for q in queries:
            qvec = embedder.encode_queries([q.text])[0]
            for mode in MODES:
                hits = search_chunks(
                    conn, q.text, qvec, k=DEPTH, source_types=q.source_types, rrf_k=settings.rrf_k, mode=mode
                )
                runs[mode][q.id] = [h.chunk_id for h in hits]
                for h in hits:
                    texts[h.chunk_id] = (h.header, h.text)
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    RUNS.write_text(
        json.dumps({"queries": [q.model_dump() for q in queries], "runs": runs}, indent=1), encoding="utf-8"
    )
    with SHEET.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "kind", "query", "case_facts", "chunk_id", "header", "text", "relevant"])
        for q in queries:
            facts = val[q.case_key].case_facts[:400]
            for chunk_id in pool({m: runs[m][q.id] for m in MODES}):
                header, text = texts[chunk_id]
                w.writerow([q.id, q.kind, q.text, facts, chunk_id, header, text[:600], ""])
    print(f"wrote {RUNS} and {SHEET}; fill the relevant column with 1 or 0")


def run_score(out: Path) -> None:
    data = json.loads(RUNS.read_text(encoding="utf-8"))
    labels: dict[str, set[str]] = {q["id"]: set() for q in data["queries"]}
    unlabeled = 0
    with SHEET.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mark = row["relevant"].strip()
            if mark not in {"0", "1"}:
                unlabeled += 1
            elif mark == "1":
                labels[row["query_id"]].add(row["chunk_id"])
    if unlabeled:
        raise SystemExit(f"{unlabeled} pooled chunks have no 0/1 label yet")
    result = {"depth": DEPTH, "queries": len(labels), "by_mode": score(data["runs"], labels)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result["by_mode"], indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--out", type=Path, default=Path("reports/retrieval.json"))
    args = parser.parse_args()
    if args.cmd == "pool":
        run_pool(args.n, args.seed)
    else:
        run_score(args.out)


if __name__ == "__main__":
    main()
