"""Hybrid search on a real Postgres. Vectors are hand made so the expected order is known."""

import numpy as np
import pytest

from appealai.retrieval.chunking import Chunk
from appealai.retrieval.search import (
    Hit,
    rrf,
    search_chunks,
    search_won_cases,
    upsert_chunks,
    upsert_won_cases,
)

pytestmark = pytest.mark.db


def unit(*xs: float) -> np.ndarray:
    v = np.zeros(384, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


def chunk(cid: str, text: str, source_type="guideline", doc_id="d1", criterion_id=None) -> Chunk:
    return Chunk(
        id=cid,
        source_type=source_type,
        doc_id=doc_id,
        criterion_id=criterion_id,
        section="s",
        header="h",
        text=text,
        url="u",
    )


@pytest.fixture
def corpus(db):
    upsert_chunks(
        db,
        [
            chunk("exact", "Xolairum dosing for asthma."),
            chunk("para", "Anti IgE therapy for allergic airway disease."),
            chunk("other", "Hip replacement rehabilitation.", source_type="pubmed", doc_id="d2"),
            chunk(
                "crit",
                "Patient has failed two inhaled steroids.",
                source_type="coverage_policy",
                doc_id="NCD_1",
                criterion_id="NCD_1_C1",
            ),
        ],
        np.stack([unit(0, 1), unit(1, 0.1), unit(0, 0, 1), unit(0.9, 0.2)]),
    )
    return db


def test_exact_term_is_found_by_text_search(corpus):
    hits = search_chunks(corpus, "xolairum", unit(0, 0, 0, 1), k=4)
    assert hits[0].chunk_id == "exact"
    assert hits[0].sparse_rank == 1


def test_paraphrase_is_found_by_vector_search(corpus):
    hits = search_chunks(corpus, "zzz", unit(1, 0), k=2)
    assert [h.chunk_id for h in hits] == ["para", "crit"]
    assert all(h.sparse_rank is None for h in hits)


def test_fused_order_matches_hand_computed_rrf(corpus):
    hits = search_chunks(corpus, "asthma steroids", unit(1, 0), k=4, rrf_k=60)
    dense = ["para", "crit", "exact", "other"]
    sparse = [h.chunk_id for h in search_chunks(corpus, "asthma steroids", unit(1, 0), k=4, mode="sparse")]
    expected = rrf([dense, sparse], k=60)
    assert [h.chunk_id for h in hits] == expected[:4]


def test_filters_apply_to_both_retrievers(corpus):
    hits = search_chunks(corpus, "asthma", unit(1, 0), k=4, source_types=["coverage_policy"])
    assert [h.chunk_id for h in hits] == ["crit"]
    assert hits[0].criterion_id == "NCD_1_C1"
    assert [h.chunk_id for h in search_chunks(corpus, "asthma", unit(1, 0), k=4, doc_ids=["d2"])] == ["other"]


def test_won_cases_exclude_the_case_itself_and_near_copies(db):
    rows = [
        ("A", 2019, "Patient requested Drugex for asthma.", unit(1, 0)),
        ("B", 2018, "Patient requested Drugex for asthma again.", unit(1, 0.01)),
        ("C", 2017, "Patient requested Drugex for wheeze.", unit(1, 0.6)),
    ]
    upsert_won_cases(
        db,
        [(k, y, "experimental", "Pharmacy", f, "reasoning") for k, y, f, _ in rows],
        np.stack([v for *_, v in rows]),
    )
    hits = search_won_cases(db, "Drugex asthma", unit(1, 0), exclude_keys={"A"}, max_similarity=0.97, k=3)
    assert [h.chunk_id for h in hits] == ["C"]


def test_won_cases_refuse_years_after_training(db):
    import psycopg

    with pytest.raises(psycopg.errors.CheckViolation):
        upsert_won_cases(db, [("Z", 2023, "x", "y", "f", "r")], np.stack([unit(1)]))


def test_hit_is_a_model():
    assert Hit.model_fields.keys() >= {"chunk_id", "text", "header", "source_type", "criterion_id", "score"}


@pytest.mark.db
def test_near_copies_are_judged_on_the_copy_vector_not_the_query_vector(db):
    """A query embedding (with BGE's query prefix) of a case scores only about 0.96 against the stored
    passage of the very same text, so copies must be judged passage to passage."""
    rows = [("A", 2019, unit(1, 0)), ("C", 2017, unit(1, 0.6))]
    upsert_won_cases(
        db,
        [(k, y, "experimental", "Pharmacy", "Patient requested Drugex.", "reasoning") for k, y, _ in rows],
        np.stack([v for *_, v in rows]),
    )
    hits = search_won_cases(
        db, "Drugex", unit(1, 0.3), copy_vec=unit(1, 0), exclude_keys=set(), max_similarity=0.97, k=3
    )
    assert [h.chunk_id for h in hits] == ["C"]
