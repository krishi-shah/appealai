"""Indications and usage sections of FDA drug labels from openFDA (CC0, with exceptions noted by openFDA)."""

import re
import time
from collections.abc import Iterable, Iterator
from typing import Any

import httpx

from appealai.config import Settings
from appealai.ingest.documents import Document, Section
from appealai.ingest.manifest import USER_AGENT

URL = "https://api.fda.gov/drug/label.json"
LICENSE = "CC0-1.0 (openFDA)"
_SECTION_NUMBER = re.compile(r"^\s*\d*\s*INDICATIONS\s*(AND|&)\s*USAGE\s*", re.I)


def label_to_document(label: dict[str, Any]) -> Document:
    names = label.get("openfda", {})
    brand = (names.get("brand_name") or ["Unknown"])[0]
    generic = (names.get("generic_name") or [""])[0]
    text = " ".join(_SECTION_NUMBER.sub("", t, count=1) for t in label["indications_and_usage"])
    return Document(
        doc_id=f"fda:{label['set_id']}",
        source_type="fda_label",
        title=f"{brand} ({generic.lower()})" if generic else brand,
        url=f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={label['set_id']}",
        license=LICENSE,
        sections=[Section(name="Indications and usage", text=" ".join(text.split()))],
    )


def find_label(name: str, client: httpx.Client) -> Document | None:
    query = (
        f'(openfda.brand_name:"{name}" OR openfda.generic_name:"{name}") AND _exists_:indications_and_usage'
    )
    r = client.get(URL, params={"search": query, "limit": 1})
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return label_to_document(r.json()["results"][0])


def ingest_names(names: Iterable[str], pause: float = 0.3) -> Iterator[Document]:
    """Without an API key openFDA allows about 1,000 requests a day, so names are looked up once each."""
    seen: set[str] = set()
    with httpx.Client(timeout=30, headers={"User-Agent": USER_AGENT}) as client:
        for name in dict.fromkeys(names):
            doc = find_label(name, client)
            if doc and doc.doc_id not in seen:
                seen.add(doc.doc_id)
                yield doc
            time.sleep(pause)


def ingest(settings: Settings, limit: int | None = None) -> Iterator[Document]:
    from appealai.ingest.terms import drug_names

    yield from ingest_names(drug_names(settings)[:limit])
