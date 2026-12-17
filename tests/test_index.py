import numpy as np
import pytest

from appealai.ingest.documents import Document, Section
from appealai.retrieval.index import index_chunks, select_chunks


def doc(doc_id, source_type, text, n=1) -> Document:
    return Document(
        doc_id=doc_id,
        source_type=source_type,
        title=doc_id,
        url="u",
        license="L",
        sections=[Section(name=f"s{i}", text=text) for i in range(n)],
    )


def test_budget_keeps_every_non_guideline_and_the_most_relevant_guidelines():
    docs = [
        doc("pol", "coverage_policy", "Coverage text."),
        doc("g_off", "guideline", "Pizza dough and yeast.", n=2),
        doc("g_on", "guideline", "Botox for migraine and spasticity.", n=2),
        doc("pm", "pubmed", "Abstract."),
    ]
    chunks = select_chunks(docs, budget=4, terms=["botox", "migraine", "spasticity"])
    assert sorted({c.doc_id for c in chunks}) == ["g_on", "pm", "pol"]


class FakeEmbedder:
    calls = 0

    def encode_passages(self, texts):
        FakeEmbedder.calls += len(texts)
        return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384)


@pytest.mark.db
def test_indexing_twice_only_embeds_new_chunks(db):
    from appealai.retrieval.chunking import chunk_document

    chunks = chunk_document(doc("pol", "coverage_policy", "Coverage text.", n=3))
    assert index_chunks(db, chunks, FakeEmbedder()) == 3
    assert index_chunks(db, chunks, FakeEmbedder()) == 0
    assert FakeEmbedder.calls == 3


def test_won_case_pool_is_full_overturns_and_a_limit_takes_a_stable_subset():
    from appealai.retrieval.index import won_case_pool
    from tests.test_demo_denials import record

    def c(key, overturned=True, partial=False):
        return record().model_copy(update=dict(key=key, overturned=overturned, partially_overturned=partial))

    cases = [c("B"), c("A"), c("U", overturned=False), c("P", partial=True), c("C")]
    assert [x.key for x in won_case_pool(cases)] == ["A", "B", "C"]
    assert [x.key for x in won_case_pool(cases, limit=2)] == ["A", "B"]
