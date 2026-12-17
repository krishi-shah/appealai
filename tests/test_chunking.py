import numpy as np
import pytest

from appealai.ingest.documents import Criterion, Document, Section
from appealai.retrieval.chunking import MAX_WORDS, chunk_document, normalize
from appealai.retrieval.embed import QUERY_PREFIX, Embedder


def doc(sections) -> Document:
    return Document(
        doc_id="d1", source_type="guideline", title="Gout care", url="u", license="L", sections=sections
    )


def test_each_criterion_is_its_own_chunk_with_its_id():
    d = doc(
        [
            Section(
                name="Coverage",
                text="Intro.",
                criteria=[
                    Criterion(id="NCD_1_C1", text="Pain for 3 months."),
                    Criterion(id="NCD_1_C2", text="Failed therapy."),
                ],
            )
        ]
    )
    chunks = chunk_document(d)
    crit = [c for c in chunks if c.criterion_id]
    assert [(c.criterion_id, c.text) for c in crit] == [
        ("NCD_1_C1", "Pain for 3 months."),
        ("NCD_1_C2", "Failed therapy."),
    ]


def test_paragraphs_are_packed_up_to_the_limit_and_never_split_mid_paragraph_when_short():
    paras = ["word " * 120, "word " * 120, "word " * 120]
    chunks = chunk_document(doc([Section(name="Advice", text="\n\n".join(paras))]))
    assert [len(c.text.split()) for c in chunks] == [240, 120]


def test_a_paragraph_longer_than_the_limit_is_split_on_sentences():
    long = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_document(doc([Section(name="", text=long)]))
    assert all(len(c.text.split()) <= MAX_WORDS for c in chunks)
    assert " ".join(c.text for c in chunks) == long


def test_header_ids_and_whitespace():
    [c] = chunk_document(doc([Section(name="Advice", text="Offer   drug\nA.")]))
    assert c.header == "guideline | Gout care | Advice"
    assert c.text == "Offer drug A."
    assert c.id == "d1#0.0"
    assert chunk_document(doc([Section(name="Advice", text="Offer   drug\nA.")]))[0].id == c.id


@pytest.mark.slow
def test_embeddings_are_unit_length_and_queries_get_the_prefix(monkeypatch):
    e = Embedder("BAAI/bge-small-en-v1.5")
    seen = []
    real = e._model.embed
    monkeypatch.setattr(e._model, "embed", lambda texts, **k: seen.extend(texts) or real(texts, **k))
    q = e.encode_queries(["knee brace"])
    p = e.encode_passages(["A knee brace supports the joint."])
    assert q.shape == p.shape == (1, 384)
    assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-3)
    assert seen == [QUERY_PREFIX + "knee brace", "A knee brace supports the joint."]


def test_chunk_text_uses_plain_quotes_and_dashes():
    [c] = chunk_document(doc([Section(name="", text="The plan\u2019s rule \u2013 see &amp; note.")]))
    assert c.text == "The plan's rule - see & note."


def test_normalize_drops_nul_and_other_control_characters():
    """Postgres text cannot hold NUL; one source document had it and stopped the index job."""
    assert normalize("Coverage\x00 requires\x07 prior\x1f auth.") == "Coverage requires prior auth."
