"""Parsers for the retrieval sources, run on small invented fixtures."""

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from appealai.ingest import hicric, openfda, pubmed
from appealai.ingest.documents import Document


def write_parquet(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_hicric_keeps_only_chosen_guideline_publishers(tmp_path):
    rows = [
        {
            "text": "# Scope\nAdults with gout.\n\n# Advice\nOffer drug A.",
            "tags": ["nice", "kb"],
            "source_url": "u1",
            "source_md5": "m1",
        },
        {"text": "Wiki text.", "tags": ["wikidoc", "kb"], "source_url": "u2", "source_md5": "m2"},
        {"text": "   ", "tags": ["cdc", "kb"], "source_url": "u3", "source_md5": "m3"},
    ]
    write_parquet(tmp_path / "g.parquet", rows)
    docs = list(
        hicric.read_documents([tmp_path / "g.parquet"], "guideline", keep_tags=hicric.GUIDELINE_PUBLISHERS)
    )
    assert [d.doc_id for d in docs] == ["hicric:m1:g:0"]
    assert [s.name for s in docs[0].sections] == ["Scope", "Advice"]
    assert docs[0].sections[1].text == "Offer drug A."
    assert docs[0].license == "CC-BY-SA-4.0"


def test_rows_from_the_same_source_file_get_their_own_ids(tmp_path):
    rows = [{"text": t, "tags": ["kb"], "source_url": "u", "source_md5": "same"} for t in ("A.", "B.")]
    write_parquet(tmp_path / "p.parquet", rows)
    docs = list(hicric.read_documents([tmp_path / "p.parquet"], "coverage_policy"))
    assert len({d.doc_id for d in docs}) == 2


def test_hicric_refuses_case_descriptions():
    with pytest.raises(ValueError, match="case-description"):
        hicric.parquet_url("case-description", 0)


def test_openfda_label_becomes_one_indications_document():
    label = {
        "id": "abc",
        "set_id": "set1",
        "indications_and_usage": ["1 INDICATIONS AND USAGE DRUGEX is indicated for adults with gout."],
        "openfda": {"brand_name": ["Drugex"], "generic_name": ["drugexumab"]},
    }
    doc = openfda.label_to_document(label)
    assert doc.doc_id == "fda:set1"
    assert doc.title == "Drugex (drugexumab)"
    assert doc.sections[0].text == "DRUGEX is indicated for adults with gout."


def test_openfda_search_returns_none_for_unknown_drug():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404, json={})))
    assert openfda.find_label("Notadrug", client=client) is None


PUBMED_XML = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID><Article>
<ArticleTitle>Drug A for gout: a review.</ArticleTitle>
<Abstract><AbstractText Label="BACKGROUND">Gout is common.</AbstractText>
<AbstractText Label="RESULTS">Drug A <i>lowered</i> flares.</AbstractText></Abstract>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>456</PMID><Article><ArticleTitle>No abstract</ArticleTitle></Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""


def test_pubmed_parses_structured_abstracts_and_skips_empty_ones():
    docs = pubmed.parse_articles(PUBMED_XML)
    assert len(docs) == 1
    d: Document = docs[0]
    assert (d.doc_id, d.title, d.url) == (
        "pubmed:123",
        "Drug A for gout: a review.",
        "https://pubmed.ncbi.nlm.nih.gov/123/",
    )
    assert [(s.name, s.text) for s in d.sections] == [
        ("BACKGROUND", "Gout is common."),
        ("RESULTS", "Drug A lowered flares."),
    ]


def test_pubmed_query_asks_for_reviews_and_guidelines():
    q = pubmed.build_query("proton beam therapy")
    assert '"proton beam therapy"[tiab]' in q
    assert "systematic review[pt]" in q and "guideline[pt]" in q


def test_pubmed_retries_after_a_network_timeout(monkeypatch):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow", request=request)
        if "esearch" in request.url.path:
            return httpx.Response(200, json={"esearchresult": {"idlist": ["123"]}})
        return httpx.Response(200, text=PUBMED_XML)

    real_client = httpx.Client
    monkeypatch.setattr(
        pubmed.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler))
    )
    monkeypatch.setattr(pubmed.time, "sleep", lambda s: None)
    from appealai.config import Settings

    docs = list(pubmed.ingest_terms(["gout"], Settings()))
    assert [d.doc_id for d in docs] == ["pubmed:123"]


def test_hicric_limit_applies_to_each_part_so_a_small_corpus_has_every_source_type(monkeypatch, tmp_path):
    from appealai.config import Settings
    from appealai.ingest import hicric

    monkeypatch.setattr(hicric, "fetch", lambda url, dest, **kw: dest)

    def fake_docs(paths, source_type, tags):
        for i in range(5):
            yield source_type, i

    monkeypatch.setattr(hicric, "read_documents", fake_docs)
    got = list(hicric.ingest(Settings(data_dir=tmp_path), limit=2))
    assert got == [(t, i) for t in ("coverage_policy", "regulation", "guideline") for i in range(2)]
