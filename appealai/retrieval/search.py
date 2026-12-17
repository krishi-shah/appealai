"""Hybrid search: HNSW cosine search and Postgres full text search, fused by reciprocal rank in one query."""

import re
from collections.abc import Sequence
from typing import Literal

import numpy as np
import psycopg
from pydantic import BaseModel

from appealai.retrieval.chunking import Chunk

Mode = Literal["hybrid", "dense", "sparse"]
_TOKEN = re.compile(r"[a-z0-9]+")


class Hit(BaseModel):
    chunk_id: str
    text: str
    header: str
    source_type: str
    doc_id: str
    criterion_id: str | None
    url: str
    score: float
    dense_rank: int | None
    sparse_rank: int | None


def to_or_tsquery(query: str) -> str:
    """OR the words together, so one missing word does not empty the text search."""
    return " | ".join(dict.fromkeys(t for t in _TOKEN.findall(query.lower()) if len(t) > 1))


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[str]:
    """Reference fusion in Python, used to check the SQL."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


_FILTERS = """
      (%(source_types)s::text[] IS NULL OR c.source_type = ANY(%(source_types)s::text[]))
  AND (%(doc_ids)s::text[] IS NULL OR c.doc_id = ANY(%(doc_ids)s::text[]))
"""

HYBRID_SQL = f"""
WITH dense AS (
    SELECT c.id, row_number() OVER (ORDER BY c.embedding <=> %(qvec)s) AS rank
    FROM chunks c
    WHERE {_FILTERS}
    ORDER BY c.embedding <=> %(qvec)s
    LIMIT %(dense_limit)s
),
sparse AS (
    SELECT c.id, row_number() OVER (ORDER BY ts_rank_cd(c.tsv, q) DESC, c.id) AS rank
    FROM chunks c, to_tsquery('english', %(tsq)s) q
    WHERE %(tsq)s <> '' AND c.tsv @@ q AND {_FILTERS}
    ORDER BY ts_rank_cd(c.tsv, q) DESC, c.id
    LIMIT %(sparse_limit)s
),
fused AS (
    SELECT id,
           SUM(1.0 / (%(rrf_k)s + rank)) AS score,
           MIN(rank) FILTER (WHERE src = 'dense') AS dense_rank,
           MIN(rank) FILTER (WHERE src = 'sparse') AS sparse_rank
    FROM (SELECT id, rank, 'dense' AS src FROM dense UNION ALL SELECT id, rank, 'sparse' FROM sparse) u
    GROUP BY id
)
SELECT c.id, c.text, c.header, c.source_type, c.doc_id, c.criterion_id, c.url,
       f.score, f.dense_rank, f.sparse_rank
FROM fused f JOIN chunks c ON c.id = f.id
ORDER BY f.score DESC, c.id
LIMIT %(k)s
"""

WON_SQL = """
WITH dense AS (
    SELECT w.key, row_number() OVER (ORDER BY w.embedding <=> %(qvec)s) AS rank
    FROM won_cases w
    WHERE NOT (w.key = ANY(%(exclude)s::text[]))
      AND (%(max_sim)s::float IS NULL OR 1 - (w.embedding <=> %(cvec)s) <= %(max_sim)s::float)
    ORDER BY w.embedding <=> %(qvec)s
    LIMIT %(limit)s
),
sparse AS (
    SELECT w.key, row_number() OVER (ORDER BY ts_rank_cd(w.tsv, q) DESC, w.key) AS rank
    FROM won_cases w, to_tsquery('english', %(tsq)s) q
    WHERE %(tsq)s <> '' AND w.tsv @@ q AND NOT (w.key = ANY(%(exclude)s::text[]))
      AND (%(max_sim)s::float IS NULL OR 1 - (w.embedding <=> %(cvec)s) <= %(max_sim)s::float)
    ORDER BY ts_rank_cd(w.tsv, q) DESC, w.key
    LIMIT %(limit)s
),
fused AS (
    SELECT key, SUM(1.0 / (%(rrf_k)s + rank)) AS score,
           MIN(rank) FILTER (WHERE src = 'dense') AS dense_rank,
           MIN(rank) FILTER (WHERE src = 'sparse') AS sparse_rank
    FROM (SELECT key, rank, 'dense' AS src FROM dense UNION ALL SELECT key, rank, 'sparse' FROM sparse) u
    GROUP BY key
)
SELECT w.key, w.reasoning, w.case_facts, w.review_type, w.treatment_category, f.score, f.dense_rank, f.sparse_rank
FROM fused f JOIN won_cases w ON w.key = f.key
ORDER BY f.score DESC, w.key
LIMIT %(k)s
"""


def _configure(conn: psycopg.Connection) -> None:
    from pgvector.psycopg import register_vector

    register_vector(conn)
    # Without this, a filtered HNSW search can return fewer rows than asked for.
    conn.execute("SET hnsw.iterative_scan = relaxed_order")


def search_chunks(
    conn: psycopg.Connection,
    query: str,
    qvec: np.ndarray,
    *,
    k: int = 8,
    source_types: list[str] | None = None,
    doc_ids: list[str] | None = None,
    candidates: int = 40,
    rrf_k: int = 60,
    mode: Mode = "hybrid",
) -> list[Hit]:
    _configure(conn)
    params = {
        "qvec": qvec,
        "tsq": to_or_tsquery(query),
        "dense_limit": 0 if mode == "sparse" else candidates,
        "sparse_limit": 0 if mode == "dense" else candidates,
        "rrf_k": rrf_k,
        "k": k,
        "source_types": source_types,
        "doc_ids": doc_ids,
    }
    rows = conn.execute(HYBRID_SQL, params).fetchall()
    return [
        Hit(
            chunk_id=r[0],
            text=r[1],
            header=r[2],
            source_type=r[3],
            doc_id=r[4],
            criterion_id=r[5],
            url=r[6],
            score=float(r[7]),
            dense_rank=r[8],
            sparse_rank=r[9],
        )
        for r in rows
    ]


def search_won_cases(
    conn: psycopg.Connection,
    case_facts: str,
    qvec: np.ndarray,
    *,
    exclude_keys: set[str],
    max_similarity: float | None = None,
    copy_vec: np.ndarray | None = None,
    k: int = 3,
    rrf_k: int = 60,
) -> list[Hit]:
    """Past overturned cases like this one. In training and evaluation, pass the case's own key and a
    max_similarity so the answer cannot leak in through itself or a near copy.

    qvec ranks; copy_vec (default qvec) judges copies. Pass the passage embedding of case_facts as
    copy_vec: a query embedding of the very same text scores only about 0.96 against its stored passage."""
    _configure(conn)
    params = {
        "qvec": qvec,
        "tsq": to_or_tsquery(case_facts),
        "exclude": sorted(exclude_keys),
        "cvec": qvec if copy_vec is None else copy_vec,
        "max_sim": max_similarity,
        "limit": 40,
        "rrf_k": rrf_k,
        "k": k,
    }
    rows = conn.execute(WON_SQL, params).fetchall()
    return [
        Hit(
            chunk_id=r[0],
            text=r[1],
            header=f"won appeal | {r[3]} | {r[4]}",
            source_type="won_case",
            doc_id=r[0],
            criterion_id=None,
            url="",
            score=float(r[5]),
            dense_rank=r[6],
            sparse_rank=r[7],
        )
        for r in rows
    ]


def upsert_chunks(conn: psycopg.Connection, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
    _configure(conn)
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO chunks (id, source_type, doc_id, criterion_id, section, header, text, url, embedding)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text, header = EXCLUDED.header,
                   embedding = EXCLUDED.embedding, criterion_id = EXCLUDED.criterion_id""",
            [
                (c.id, c.source_type, c.doc_id, c.criterion_id, c.section, c.header, c.text, c.url, v)
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )


def upsert_won_cases(
    conn: psycopg.Connection, rows: Sequence[tuple[str, int, str, str, str, str]], vectors: np.ndarray
) -> None:
    """rows: (key, report_year, review_type, treatment_category, case_facts, reasoning)."""
    _configure(conn)
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO won_cases (key, report_year, review_type, treatment_category, case_facts, reasoning, embedding)
               VALUES (%s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (key) DO UPDATE SET case_facts = EXCLUDED.case_facts, reasoning = EXCLUDED.reasoning,
                   embedding = EXCLUDED.embedding""",
            [(*r, v) for r, v in zip(rows, vectors, strict=True)],
        )
