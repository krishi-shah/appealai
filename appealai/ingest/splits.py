"""Frozen splits by year. The id lists are committed; the case text is rebuilt locally from the raw file."""

import argparse
import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from appealai.config import Settings, get_settings
from appealai.ingest.findings_splitter import SplitFindings, find_leaks, split_findings
from appealai.ingest.imr import IMR_SHA256, ImrCase, download_imr, load_imr

SplitName = Literal["train", "val", "test", "audit"]
SPLIT_NAMES: tuple[SplitName, ...] = ("train", "val", "test", "audit")
SPLITS_DIR = Path(__file__).parents[2] / "evals" / "datasets" / "splits"
AUDIT_SIZE = 100


class SplitsChanged(RuntimeError):
    """A frozen split file no longer matches its lock."""


class CaseRecord(ImrCase, SplitFindings):
    pass


def _fingerprint(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def assign_splits(cases: Iterable[ImrCase], audit_size: int = AUDIT_SIZE) -> dict[SplitName, list[str]]:
    """Train to 2020, validation 2021 and 2022, test from 2023.

    The audit set is taken out of the test years so people can read it to check the findings splitter
    without ever looking at the test set.
    """
    splits: dict[SplitName, list[str]] = {name: [] for name in SPLIT_NAMES}
    seen: dict[str, SplitName] = {}
    for c in sorted(cases, key=lambda c: (c.report_year, c.key)):
        if not split_findings(c.findings).case_facts:
            continue
        name: SplitName = "train" if c.report_year <= 2020 else "val" if c.report_year <= 2022 else "test"
        if seen.setdefault(_fingerprint(c.findings), name) == name:
            splits[name].append(c.key)
    splits["audit"] = sorted(sorted(splits["test"], key=_hash)[:audit_size])
    splits["test"] = sorted(set(splits["test"]) - set(splits["audit"]))
    return splits


def write_splits(splits: dict[SplitName, list[str]], directory: Path = SPLITS_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    lock: dict[str, object] = {"imr_sha256": IMR_SHA256, "files": {}}
    files = {}
    for name, keys in splits.items():
        text = "".join(f"{k}\n" for k in keys)
        (directory / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")
        files[name] = {"sha256": _hash(text), "count": len(keys)}
    lock["files"] = files
    (directory / "splits.lock.json").write_text(
        json.dumps(lock, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def read_ids(name: SplitName, directory: Path = SPLITS_DIR) -> list[str]:
    text = (directory / f"{name}.txt").read_text(encoding="utf-8")
    lock = json.loads((directory / "splits.lock.json").read_text(encoding="utf-8"))
    if _hash(text) != lock["files"][name]["sha256"]:
        raise SplitsChanged(f"{name}.txt does not match splits.lock.json")
    return text.split()


def load_split(name: SplitName, settings: Settings | None = None) -> list[CaseRecord]:
    cases = {c.key: c for c in load_imr(download_imr(settings or get_settings()))}
    return [
        CaseRecord(**cases[k].model_dump(), **split_findings(cases[k].findings).model_dump())
        for k in read_ids(name)
    ]


def check_leakage() -> int:
    """Count cases in every split whose facts contain outcome words."""
    bad = 0
    for name in SPLIT_NAMES:
        records = load_split(name)
        leaking = [(r.key, find_leaks(r.case_facts)) for r in records if find_leaks(r.case_facts)]
        bad += len(leaking)
        print(f"{name}: {len(records)} cases, {len(leaking)} with leaks {leaking[:5]}")
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "check-leakage"])
    args = parser.parse_args()
    if args.command == "check-leakage":
        raise SystemExit(1 if check_leakage() else 0)
    if (SPLITS_DIR / "splits.lock.json").exists():
        raise SystemExit(
            "Splits are already frozen. Delete the lock file by hand if you really mean to redo them."
        )
    write_splits(assign_splits(load_imr(download_imr(get_settings()))))


if __name__ == "__main__":
    main()
