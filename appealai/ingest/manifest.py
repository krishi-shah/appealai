"""Cached downloads with a manifest that records where every raw file came from."""

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import httpx

USER_AGENT = "appealai-research-demo/0.1"


class ChangedUpstream(RuntimeError):
    """A file does not match the hash this project is pinned to."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _check(path: Path, expected: str | None) -> str:
    actual = sha256_file(path)
    if expected and actual != expected:
        raise ChangedUpstream(f"{path.name}: expected sha256 {expected}, got {actual}")
    return actual


def fetch(
    url: str,
    dest: Path,
    *,
    license: str,
    source: str,
    sha256: str | None = None,
    refresh: bool = False,
    client: httpx.Client | None = None,
) -> Path:
    """Download url to dest once. Later calls reuse the file and only recheck its hash."""
    if dest.exists() and not refresh:
        _check(dest, sha256)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    http = client or httpx.Client(timeout=120, follow_redirects=True, headers={"User-Agent": USER_AGENT})
    try:
        with http.stream("GET", url) as r:
            r.raise_for_status()
            with part.open("wb") as f:
                for block in r.iter_bytes():
                    f.write(block)
        digest = _check(part, sha256)
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)
        if client is None:
            http.close()

    manifest = dest.parent / "manifest.json"
    entries = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    entries[dest.name] = {
        "url": url,
        "source": source,
        "license": license,
        "sha256": digest,
        "bytes": dest.stat().st_size,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    manifest.write_text(json.dumps(entries, indent=2, sort_keys=True), encoding="utf-8")
    return dest
