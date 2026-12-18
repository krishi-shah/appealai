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
from appealai.agent.prompts import retry_message
from appealai.agent.schemas import AppealLetter, VerificationReport, letter_schema
from appealai.agent.verify import verify
from appealai.synth.examples import WriterExample
from appealai.synth.repair import MIN_CLAIMS, prune, snap_quotes

GUIDE = """

The independent reviewer who decided this case wrote the reasoning below. Use it only as a guide to which
arguments won. Do not cite it and do not mention a reviewer. Make an argument only if you can quote the
evidence above word for word to support it; leave out any point the evidence does not support. Copy each
quote character for character from the evidence it cites. Do not use a number, date or name from this
reasoning unless the evidence you cite for that claim contains it. Write at least {min_claims} claims, and
support at least one of them with a policy (P) or medical evidence (E) passage when the evidence above has one.

Reviewer's reasoning:
{reasoning}"""


def teacher_messages(ex: WriterExample) -> list[dict[str, str]]:
    system, user = ex.messages
    return [
        system,
        {
            "role": "user",
            "content": user["content"] + GUIDE.format(reasoning=ex.source_reasoning, min_claims=MIN_CLAIMS),
        },
    ]


def _repaired(
    letter: AppealLetter, store: EvidenceStore, criteria: list[str]
) -> tuple[AppealLetter, VerificationReport, list[str]]:
    """Snap near exact quotes to the source, then, if claims still fail, try the letter without them."""
    repairs: list[str] = []
    snapped, changed = snap_quotes(letter, {k: v.text for k, v in store.items.items()})
    if changed:
        letter, repairs = snapped, ["snap"]
    report = verify(letter, store, criteria)
    if report.passed:
        return letter, report, repairs
    bad = sorted({p.claim_index for p in report.problems if p.claim_index is not None})
    pruned = prune(letter, bad) if bad else None
    if pruned is not None:
        pruned_report = verify(pruned, store, criteria)
        if pruned_report.passed:
            return pruned, pruned_report, [*repairs, "prune"]
    return letter, report, repairs


def quality_problems(letter: AppealLetter, store: EvidenceStore) -> dict[str, str]:
    """Training letters must argue, not just pass: enough claims, and policy or medical support if offered."""
    problems: dict[str, str] = {}
    claims = letter.claims()
    if len(claims) < MIN_CLAIMS:
        problems["too_few_claims"] = f"Write at least {MIN_CLAIMS} claims; this letter has {len(claims)}."
    offered = {k for k in store.items if k[0] in "PE"}
    if offered and not any(e in offered for c in claims for e in c.evidence_ids):
        problems["no_policy_or_medical_evidence"] = (
            "Support at least one claim with a policy (P) or medical evidence (E) passage, quoted exactly."
        )
    return problems


def rewrite(ex: WriterExample, teacher: ChatClient) -> dict[str, Any]:
    """Draft, repair, and if it still fails, one more draft with the verifier's problems, as at serving time."""
    store = EvidenceStore(items={k: Evidence(**v) for k, v in ex.evidence.items()})
    schema = letter_schema(list(store.items), ex.required_criteria)
    messages = teacher_messages(ex)
    out: dict[str, Any] = {"key": ex.key}
    letter: AppealLetter | None = None
    report: VerificationReport | None = None
    for attempt in range(2):
        try:
            draft = teacher.structured(messages, AppealLetter, json_schema=schema)
        except DraftError:
            continue
        letter, report, repairs = _repaired(draft, store, ex.required_criteria)
        quality = quality_problems(letter, store) if report.passed else {}
        if report.passed and not quality:
            content = letter.model_dump_json()
            return out | {
                "passed": True,
                "problems": [],
                "repairs": (["retry"] if attempt else []) + repairs,
                "messages": [*ex.messages, {"role": "assistant", "content": content}],
            }
        messages = [
            *messages,
            {"role": "assistant", "content": draft.model_dump_json()},
            retry_message([p.message for p in report.problems] + list(quality.values())),
        ]
    if letter is None or report is None:
        return out | {"passed": False, "problems": ["invalid_output"]}
    return out | {
        "passed": False,
        "problems": sorted({p.code for p in report.problems} | set(quality)),
        "letter": letter.model_dump_json(),
    }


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
