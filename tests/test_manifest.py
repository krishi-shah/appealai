import json

import httpx
import pytest

from appealai.ingest.manifest import ChangedUpstream, fetch


def client(body: bytes, calls: list):
    def handler(request):
        calls.append(request)
        return httpx.Response(200, content=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_saves_file_and_records_manifest(tmp_path):
    calls: list = []
    dest = tmp_path / "raw" / "a.csv"
    fetch("https://x.test/a.csv", dest, license="CC0", source="X", client=client(b"hi", calls))
    assert dest.read_bytes() == b"hi"
    entry = json.loads((tmp_path / "raw" / "manifest.json").read_text())["a.csv"]
    assert entry["url"] == "https://x.test/a.csv"
    assert entry["license"] == "CC0"
    assert entry["sha256"].startswith("8f434346")
    assert entry["downloaded_at"]


def test_second_fetch_uses_the_cache(tmp_path):
    calls: list = []
    for _ in range(2):
        fetch("https://x.test/a", tmp_path / "a", license="CC0", source="X", client=client(b"hi", calls))
    assert len(calls) == 1


def test_wrong_hash_raises_and_leaves_no_file(tmp_path):
    with pytest.raises(ChangedUpstream):
        fetch(
            "https://x.test/a",
            tmp_path / "a",
            license="CC0",
            source="X",
            sha256="00",
            client=client(b"hi", []),
        )
    assert not (tmp_path / "a").exists()


def test_cached_file_that_was_altered_raises(tmp_path):
    kw = {"license": "CC0", "source": "X"}
    good = "8f434346648f6b96df89dda901c5176b10a6d83961dd3c1ac88b59b2dc327aa4"
    fetch("https://x.test/a", tmp_path / "a", sha256=good, client=client(b"hi", []), **kw)
    (tmp_path / "a").write_bytes(b"changed")
    with pytest.raises(ChangedUpstream):
        fetch("https://x.test/a", tmp_path / "a", sha256=good, client=client(b"hi", []), **kw)
