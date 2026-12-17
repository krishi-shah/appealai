"""PubMed abstracts of reviews and guidelines, through NCBI E-utilities.

Abstracts can be under publisher copyright, so they are only used locally for retrieval.
"""

import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator

import httpx

from appealai.config import Settings
from appealai.ingest.documents import Document, Section
from appealai.ingest.manifest import USER_AGENT

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "appealai-research-demo"
LICENSE = "NCBI terms; abstracts may be copyrighted, local use only"
PUBLICATION_TYPES = ("systematic review[pt]", "meta-analysis[pt]", "guideline[pt]", "practice guideline[pt]")


def build_query(term: str) -> str:
    return f'"{term}"[tiab] AND ({" OR ".join(PUBLICATION_TYPES)}) AND english[la] AND hasabstract'


def _text(el: ET.Element | None) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def parse_articles(xml: str) -> list[Document]:
    docs = []
    for art in ET.fromstring(xml).iter("PubmedArticle"):
        pmid = _text(art.find(".//MedlineCitation/PMID"))
        parts = art.findall(".//Abstract/AbstractText")
        sections = [Section(name=p.get("Label", ""), text=_text(p)) for p in parts if _text(p)]
        if not sections:
            continue
        docs.append(
            Document(
                doc_id=f"pubmed:{pmid}",
                source_type="pubmed",
                title=_text(art.find(".//ArticleTitle")),
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                license=LICENSE,
                sections=sections,
            )
        )
    return docs


def ingest_terms(terms: Iterable[str], settings: Settings, per_term: int = 15) -> Iterator[Document]:
    key = settings.ncbi_api_key.get_secret_value()
    pause = 0.11 if key else 0.35  # NCBI allows 10 requests a second with a key, 3 without
    base = {"tool": TOOL, **({"api_key": key} if key else {})}
    seen: set[str] = set()
    with httpx.Client(timeout=60, headers={"User-Agent": USER_AGENT}) as client:

        def get(path: str, **params: str | int) -> httpx.Response:
            for attempt in range(6):
                time.sleep(pause * 2**attempt)
                try:
                    r = client.get(f"{EUTILS}/{path}", params={**base, **params})
                except httpx.TransportError:
                    continue
                if r.status_code not in (429, 500, 502, 503, 504):
                    r.raise_for_status()
                    return r
            raise RuntimeError(f"PubMed {path} kept failing; rerun to resume from scratch for this source")

        for term in dict.fromkeys(terms):
            found = get(
                "esearch.fcgi",
                db="pubmed",
                term=build_query(term),
                retmax=per_term,
                sort="relevance",
                retmode="json",
            )
            ids = [i for i in found.json()["esearchresult"]["idlist"] if i not in seen]
            if not ids:
                continue
            seen.update(ids)
            yield from parse_articles(get("efetch.fcgi", db="pubmed", id=",".join(ids), retmode="xml").text)


def ingest(settings: Settings, limit: int | None = None) -> Iterator[Document]:
    from appealai.ingest.terms import pubmed_terms

    yield from ingest_terms(pubmed_terms(settings)[:limit], settings)
