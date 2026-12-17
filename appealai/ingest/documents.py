"""The shape every retrieval source is turned into before chunking."""

from typing import Literal

from pydantic import BaseModel

SourceType = Literal["coverage_policy", "guideline", "regulation", "pubmed", "fda_label"]


class Criterion(BaseModel):
    id: str
    text: str


class Section(BaseModel):
    name: str
    text: str
    criteria: list[Criterion] = []


class Document(BaseModel):
    doc_id: str
    source_type: SourceType
    title: str
    url: str
    license: str
    sections: list[Section]
