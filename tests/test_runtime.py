import numpy as np

from appealai.agent import runtime
from appealai.config import Settings


class FakeEmbedder:
    def encode_queries(self, texts):
        return np.full((len(texts), 2), 1.0)

    def encode_passages(self, texts):
        return np.full((len(texts), 2), 2.0)


def test_won_case_copies_are_checked_with_the_passage_embedding(monkeypatch):
    seen = {}

    def fake_search(conn, case_facts, qvec, **kw):
        seen.update(qvec=qvec, **kw)
        return []

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(runtime, "search_won_cases", fake_search)
    monkeypatch.setattr(runtime.psycopg, "connect", lambda *a, **k: FakeConn())
    retriever = runtime.PgRetriever(Settings())
    retriever.__dict__["embedder"] = FakeEmbedder()

    retriever.won_cases("facts", exclude_keys=frozenset({"K"}))

    assert seen["qvec"].tolist() == [1.0, 1.0]
    assert seen["copy_vec"].tolist() == [2.0, 2.0]
    assert seen["max_similarity"] == runtime.NEAR_COPY_SIMILARITY
    assert seen["exclude_keys"] == {"K"}
