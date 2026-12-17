"""Run the retrieval sources and save their documents as JSON lines, one file per source.

A source that already has a finished file is skipped, so a failed run can simply be restarted.
"""

import argparse
import os
from collections.abc import Callable, Iterator
from pathlib import Path

from appealai.config import Settings, get_settings
from appealai.ingest import hicric, openfda, pubmed
from appealai.ingest.documents import Document

SOURCES: dict[str, Callable[[Settings, int | None], Iterator[Document]]] = {
    "hicric": hicric.ingest,
    "openfda": openfda.ingest,
    "pubmed": pubmed.ingest,
}


def corpus_dir(settings: Settings) -> Path:
    return settings.data_dir / "corpus"


def run_source(name: str, settings: Settings, limit: int | None = None, refresh: bool = False) -> Path:
    out = corpus_dir(settings) / f"{name}.jsonl"
    if out.exists() and not refresh:
        print(f"{name}: already done ({out})")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    seen: set[str] = set()
    with part.open("w", encoding="utf-8") as f:
        for doc in SOURCES[name](settings, limit):
            if doc.doc_id in seen:
                continue
            seen.add(doc.doc_id)
            f.write(doc.model_dump_json() + "\n")
    os.replace(part, out)
    print(f"{name}: {len(seen)} documents")
    return out


def read_corpus(settings: Settings) -> Iterator[Document]:
    for path in sorted(corpus_dir(settings).glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield Document.model_validate_json(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*", choices=[*SOURCES, []], default=[])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    for name in args.sources or list(SOURCES):
        run_source(name, get_settings(), args.limit, args.refresh)


if __name__ == "__main__":
    main()
