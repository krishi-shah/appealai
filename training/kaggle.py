"""Push Kaggle jobs and their private input dataset with the official Kaggle CLI.

Credentials come from KAGGLE_USERNAME and KAGGLE_API_TOKEN in .env and are never printed.

    python training/kaggle.py dataset data/synth/pairs.jsonl [more files]    # create or update (private)
    python training/kaggle.py push training/teacher_kaggle.py --set LIMIT=50  # run on a T4 GPU
    python training/kaggle.py wait appealai-teacher
    python training/kaggle.py output appealai-teacher data/synth/kaggle
    python training/kaggle.py delete-dataset
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DATASET = "appealai-writer-prompts"
CLI = os.environ.get("KAGGLE_CLI", "uvx --quiet --with six kaggle").split()


def env() -> dict[str, str]:
    out = dict(os.environ)
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key in ("KAGGLE_USERNAME", "KAGGLE_API_TOKEN") and value.strip():
            out[key] = value.strip()
    return out


def user() -> str:
    return env()["KAGGLE_USERNAME"]


def kaggle(*args: str, check: bool = True) -> str:
    r = subprocess.run([*CLI, *args], env=env(), capture_output=True, text=True)
    text = (r.stdout + r.stderr).strip()
    if check and r.returncode:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{text}")
    return text


def dataset(files: list[Path]) -> None:
    with tempfile.TemporaryDirectory() as d:
        for f in files:
            shutil.copy(f, d)
        meta = {"title": DATASET, "id": f"{user()}/{DATASET}", "licenses": [{"name": "other"}]}
        Path(d, "dataset-metadata.json").write_text(json.dumps(meta))
        exists = DATASET in kaggle("datasets", "list", "--mine", "-s", DATASET, check=False)
        if exists:
            print(kaggle("datasets", "version", "-p", d, "-m", "update", "--dir-mode", "skip"))
        else:  # new datasets are private unless --public is passed
            print(kaggle("datasets", "create", "-p", d, "--dir-mode", "skip"))


def push(script: Path, settings: list[str]) -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    pushed = subprocess.run(
        ["git", "branch", "-r", "--contains", commit], capture_output=True, text=True
    ).stdout.strip()
    if not pushed:
        sys.exit("Push this commit first: the job installs the code from GitHub at this commit.")
    code = script.read_text(encoding="utf-8").replace('"COMMIT"', f'"{commit}"')
    for s in settings:
        name, _, value = s.partition("=")
        code, n = re.subn(rf"^{name} = .*?(  #.*)?$", f"{name} = {value}\\1", code, count=1, flags=re.M)
        if not n:
            sys.exit(f"{script} has no setting {name}")
    slug = "appealai-" + script.stem.removesuffix("_kaggle")
    with tempfile.TemporaryDirectory() as d:
        Path(d, script.name).write_text(code, encoding="utf-8")
        meta = {
            "id": f"{user()}/{slug}",
            "title": slug,
            "code_file": script.name,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [f"{user()}/{DATASET}"],
            "competition_sources": [],
            "kernel_sources": [],
        }
        Path(d, "kernel-metadata.json").write_text(json.dumps(meta))
        print(kaggle("kernels", "push", "-p", d))


def wait(slug: str, every: int = 60) -> None:
    while True:
        status = kaggle("kernels", "status", f"{user()}/{slug}").splitlines()[-1]
        if re.search(r"COMPLETE|ERROR|CANCEL", status, re.I):
            print(status)
            return
        time.sleep(every)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dataset").add_argument("files", nargs="+", type=Path)
    pp = sub.add_parser("push")
    pp.add_argument("script", type=Path)
    pp.add_argument(
        "--set", action="append", default=[], help="NAME=value, a setting at the top of the script"
    )
    sub.add_parser("wait").add_argument("slug")
    po = sub.add_parser("output")
    po.add_argument("slug")
    po.add_argument("dir", type=Path)
    sub.add_parser("delete-dataset")
    a = p.parse_args()
    if a.cmd == "dataset":
        dataset(a.files)
    elif a.cmd == "push":
        push(a.script, a.set)
    elif a.cmd == "wait":
        wait(a.slug)
    elif a.cmd == "output":
        a.dir.mkdir(parents=True, exist_ok=True)
        print(kaggle("kernels", "output", f"{user()}/{a.slug}", "-p", str(a.dir)))
    elif a.cmd == "delete-dataset":
        print(kaggle("datasets", "delete", f"{user()}/{DATASET}", "-y"))


if __name__ == "__main__":
    main()
