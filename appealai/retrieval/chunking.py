"""Turn documents into chunks. Text is normalized here, once, so quoted spans match their chunk exactly."""

import re

from pydantic import BaseModel

from appealai.ingest.documents import Document
from appealai.ingest.findings_splitter import sentences
from appealai.ingest.imr import clean_text

# About 400 tokens for BGE's word piece tokenizer.
MAX_WORDS = 300


class Chunk(BaseModel):
    id: str
    source_type: str
    doc_id: str
    criterion_id: str | None = None
    section: str
    header: str
    text: str
    url: str


# Control characters other than tab and newlines; Postgres text cannot hold NUL at all.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize(text: str) -> str:
    """Same cleanup as the case text: plain quotes and dashes, entities decoded, single spaces."""
    return clean_text(_CONTROL.sub(" ", text))


def _pieces(text: str) -> list[str]:
    """Paragraphs, with any paragraph over the limit cut into runs of sentences."""
    out: list[str] = []
    for para in (normalize(p) for p in re.split(r"\n\s*\n", text)):
        if not para:
            continue
        if len(para.split()) <= MAX_WORDS:
            out.append(para)
            continue
        run: list[str] = []
        for s in sentences(para):
            if run and len(" ".join(run + [s]).split()) > MAX_WORDS:
                out.append(" ".join(run))
                run = []
            run.append(s)
        out.append(" ".join(run))
    return out


def _pack(pieces: list[str]) -> list[str]:
    packed: list[str] = []
    for p in pieces:
        if packed and len(packed[-1].split()) + len(p.split()) <= MAX_WORDS:
            packed[-1] += " " + p
        else:
            packed.append(p)
    return packed


def chunk_document(doc: Document) -> list[Chunk]:
    chunks: list[Chunk] = []
    for si, section in enumerate(doc.sections):
        header = " | ".join(p for p in (doc.source_type, doc.title, section.name) if p)
        texts: list[tuple[str | None, str]] = [(None, t) for t in _pack(_pieces(section.text))]
        texts += [(c.id, normalize(c.text)) for c in section.criteria]
        for ci, (criterion_id, text) in enumerate(texts):
            chunks.append(
                Chunk(
                    id=f"{doc.doc_id}#{si}.{ci}",
                    source_type=doc.source_type,
                    doc_id=doc.doc_id,
                    criterion_id=criterion_id,
                    section=section.name,
                    header=header,
                    text=text,
                    url=doc.url,
                )
            )
    return chunks
