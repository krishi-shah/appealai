"""HICRIC corpus (Persius/hicric on the Hugging Face Hub), CC BY SA 4.0.

Only coverage policies, regulatory guidance and guidelines from a few publishers are used. The
case-description part holds past appeal decisions, including test years, so it must never be indexed.
"""

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import pyarrow.parquet as pq

from appealai.config import Settings
from appealai.ingest.documents import Document, Section, SourceType
from appealai.ingest.manifest import fetch

LICENSE = "CC-BY-SA-4.0"
_BASE = "https://huggingface.co/datasets/Persius/hicric/resolve/refs%2Fconvert%2Fparquet"
# Wikidoc is a wiki, and the FDA documents here are mostly about food, so both are left out.
GUIDELINE_PUBLISHERS = frozenset({"nice", "cdc", "who", "cma", "spor", "cco"})
PARTS: dict[str, tuple[SourceType, int, frozenset[str] | None]] = {
    "contract-coverage-rule-medical-policy": ("coverage_policy", 1, None),
    "regulatory-guidance": ("regulation", 1, frozenset({"kb"})),
    "clinical-guidelines": ("guideline", 2, GUIDELINE_PUBLISHERS),
}
_HEADING = re.compile(r"^#{1,4}\s+(.+?)\s*$", re.M)


def parquet_url(part: str, shard: int) -> str:
    if part not in PARTS:
        raise ValueError(f"HICRIC part {part!r} is not used (case-description would leak appeal outcomes)")
    return f"{_BASE}/{part}/train/{shard:04d}.parquet"


def split_sections(text: str) -> list[Section]:
    """Split on markdown headings; text before the first heading is its own section."""
    sections: list[Section] = []
    starts = [(m.start(), m.end(), m.group(1).strip("*_ ")) for m in _HEADING.finditer(text)]
    bounds = [(0, 0, "")] + starts
    for i, (_, body_start, name) in enumerate(bounds):
        end = bounds[i + 1][0] if i + 1 < len(bounds) else len(text)
        body = text[body_start:end].strip()
        if body:
            sections.append(Section(name=name, text=body))
    return sections


def read_documents(
    paths: Iterable[Path], source_type: SourceType, keep_tags: frozenset[str] | None = None
) -> Iterator[Document]:
    for path in paths:
        table = pq.read_table(path, columns=["text", "tags", "source_url", "source_md5"]).to_pylist()
        for i, row in enumerate(table):
            if keep_tags is not None and not keep_tags & set(row["tags"]):
                continue
            sections = split_sections(row["text"] or "")
            if not sections:
                continue
            title = next((s.name for s in sections if s.name), sections[0].text[:80])
            yield Document(
                # One source file (the whole NCD export, for example) can supply many rows.
                doc_id=f"hicric:{row['source_md5']}:{path.stem}:{i}",
                source_type=source_type,
                title=title,
                url=row["source_url"],
                license=LICENSE,
                sections=sections,
            )


def ingest(settings: Settings, limit: int | None = None) -> Iterator[Document]:
    """A limit applies to each part, so a small corpus still has policies, regulations and guidelines."""
    for part, (source_type, shards, tags) in PARTS.items():
        count = 0
        paths = [
            fetch(
                parquet_url(part, i),
                settings.data_dir / "raw" / "hicric" / f"{part}-{i:04d}.parquet",
                license=LICENSE,
                source=f"HICRIC {part}",
            )
            for i in range(shards)
        ]
        for doc in read_documents(paths, source_type, tags):
            yield doc
            count += 1
            if limit is not None and count >= limit:
                break
