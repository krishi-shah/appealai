"""Load the retrieval corpus and past winning cases into Postgres."""

import argparse
import re
import time
from collections.abc import Iterable, Sequence
from typing import Protocol

import numpy as np
import psycopg

from appealai.config import Settings, get_settings
from appealai.ingest.documents import Document
from appealai.ingest.splits import CaseRecord
from appealai.retrieval.chunking import Chunk, chunk_document
from appealai.retrieval.search import upsert_chunks, upsert_won_cases

# Embedding runs at roughly ten chunks a second on a laptop CPU, so the corpus has a budget.
DEFAULT_BUDGET = 60_000
BATCH = 256


class PassageEncoder(Protocol):
    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...


def select_chunks(docs: Iterable[Document], budget: int, terms: Sequence[str]) -> list[Chunk]:
    """Everything but guidelines is kept. Guidelines fill the rest of the budget, those that mention the most
    distinct treatment terms from the training cases first."""
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")\b", re.I
    )
    kept: list[Chunk] = []
    guidelines: list[tuple[int, str, list[Chunk]]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        if doc.source_type != "guideline":
            kept += chunks
            continue
        text = " ".join(s.text for s in doc.sections)
        hits = len({m.lower() for m in pattern.findall(text)}) if terms else 0
        if hits:
            guidelines.append((hits, doc.doc_id, chunks))
    for _, _, chunks in sorted(guidelines, key=lambda g: (-g[0], g[1])):
        if len(kept) + len(chunks) > budget:
            continue
        kept += chunks
    return kept


def index_chunks(conn: psycopg.Connection, chunks: Sequence[Chunk], embedder: PassageEncoder) -> int:
    """Embed and store chunks not already in the table. Returns how many were added."""
    have = {r[0] for r in conn.execute("SELECT id FROM chunks").fetchall()}
    todo = [c for c in chunks if c.id not in have]
    started = time.time()
    for i in range(0, len(todo), BATCH):
        batch = todo[i : i + BATCH]
        upsert_chunks(conn, batch, embedder.encode_passages([f"{c.header}\n{c.text}" for c in batch]))
        done = i + len(batch)
        if done % (BATCH * 20) == 0 or done == len(todo):
            print(f"  {done}/{len(todo)} chunks, {done / max(time.time() - started, 1e-6):.1f}/s", flush=True)
    return len(todo)


def won_case_pool(cases: Sequence[CaseRecord], limit: int | None = None) -> list[CaseRecord]:
    """Full overturns only, in key order; a limit (for CI) takes the first ones."""
    pool = sorted((c for c in cases if c.overturned and not c.partially_overturned), key=lambda c: c.key)
    return pool[:limit] if limit is not None else pool


def index_won_cases(
    conn: psycopg.Connection, settings: Settings, embedder: PassageEncoder, limit: int | None = None
) -> int:
    """Overturned training cases only, never partial overturns, searched by their case facts."""
    from appealai.ingest.splits import load_split

    cases = won_case_pool(load_split("train", settings), limit)
    have = {r[0] for r in conn.execute("SELECT key FROM won_cases").fetchall()}
    todo = [c for c in cases if c.key not in have]
    for i in range(0, len(todo), BATCH):
        batch = todo[i : i + BATCH]
        rows = [
            (c.key, c.report_year, c.review_type, c.treatment_category, c.case_facts, c.reviewer_reasoning)
            for c in batch
        ]
        upsert_won_cases(conn, rows, embedder.encode_passages([c.case_facts for c in batch]))
    return len(todo)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["chunks", "won-cases"])
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--limit", type=int, default=None, help="won-cases only: index the first N (for CI)")
    args = parser.parse_args()

    from appealai.ingest.corpus import read_corpus
    from appealai.ingest.terms import pubmed_terms
    from appealai.retrieval.embed import Embedder

    settings = get_settings()
    embedder = Embedder(settings.embedding_model)
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        if args.what == "chunks":
            chunks = select_chunks(
                read_corpus(settings), args.budget, [t for t in pubmed_terms(settings) if len(t) > 3]
            )
            print(f"{len(chunks)} chunks selected")
            print(f"{index_chunks(conn, chunks, embedder)} added")
        else:
            print(f"{index_won_cases(conn, settings, embedder, args.limit)} won cases added")


if __name__ == "__main__":
    main()
