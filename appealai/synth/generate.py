"""Teacher rewrites: turn each writer example into a cited appeal letter the verifier accepts.

The teacher (gpt-oss-20b, Apache 2.0, run on Kaggle) gets the exact prompt the student will get, plus the
real reviewer's reasoning as a guide to the arguments that won. Its letter is checked by the same verifier
used at serving time. Only letters that pass become training conversations: the student's prompt, then
the letter as the assistant's answer.

    python -m appealai.synth.generate --pairs pairs.jsonl --out rewrites.jsonl --base-url http://localhost:8080/v1
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from appealai.agent.evidence import Evidence, EvidenceStore
from appealai.agent.llm import ChatClient, DraftError, OpenAICompatibleClient
from appealai.agent.schemas import AppealLetter, letter_schema
from appealai.agent.verify import verify
from appealai.synth.examples import WriterExample

GUIDE = """

The independent reviewer who decided this case wrote the reasoning below. Use it only as a guide to which
arguments won. Do not cite it and do not mention a reviewer. Make an argument only if you can quote the
evidence above word for word to support it; leave out any point the evidence does not support.

Reviewer's reasoning:
{reasoning}"""


def teacher_messages(ex: WriterExample) -> list[dict[str, str]]:
    system, user = ex.messages
    return [
        system,
        {"role": "user", "content": user["content"] + GUIDE.format(reasoning=ex.source_reasoning)},
    ]


def rewrite(ex: WriterExample, teacher: ChatClient) -> dict[str, Any]:
    store = EvidenceStore(items={k: Evidence(**v) for k, v in ex.evidence.items()})
    out: dict[str, Any] = {"key": ex.key}
    try:
        letter = teacher.structured(
            teacher_messages(ex),
            AppealLetter,
            json_schema=letter_schema(list(store.items), ex.required_criteria),
        )
    except DraftError:
        return out | {"passed": False, "problems": ["invalid_output"]}
    report = verify(letter, store, ex.required_criteria)
    out |= {"passed": report.passed, "problems": sorted({p.code for p in report.problems})}
    if report.passed:
        out["messages"] = [*ex.messages, {"role": "assistant", "content": letter.model_dump_json()}]
    return out


def run(pairs: Path, out: Path, teacher: ChatClient, *, limit: int | None, workers: int) -> None:
    """Append one line per finished example; examples already in out are skipped, so a rerun resumes."""
    done = set()
    if out.exists():
        done = {json.loads(line)["key"] for line in out.read_text(encoding="utf-8").splitlines() if line}
    examples = [
        WriterExample.model_validate_json(line) for line in pairs.read_text(encoding="utf-8").splitlines()
    ]
    todo = [e for e in examples[:limit] if e.key not in done]
    lock = threading.Lock()

    def one(ex: WriterExample) -> None:
        try:
            row = rewrite(ex, teacher)
        except httpx.HTTPError as e:  # a server hiccup skips this example; a rerun picks it up
            print(f"{ex.key}: {e.__class__.__name__}", flush=True)
            return
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{ex.key}: {'kept' if row['passed'] else ' '.join(row['problems'])}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="gpt-oss-20b")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    teacher = OpenAICompatibleClient(
        args.base_url, args.model, temperature=0.3, max_tokens=6000, timeout=1200
    )
    run(args.pairs, args.out, teacher, limit=args.limit, workers=args.workers)


if __name__ == "__main__":
    main()
