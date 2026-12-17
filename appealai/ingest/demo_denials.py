"""Synthetic denial letters for the UI and end to end tests. Never used to measure a model.

IMR data has no denial letters, so one is written from the case facts. Insurer names are made up.
"""

import json
import random
import re
from datetime import date, timedelta
from pathlib import Path

from pydantic import BaseModel

from appealai.ingest.splits import CaseRecord

INSURERS = (
    "Golden Poppy Health Plan",
    "Pacific Crest Health",
    "Sierra Meadow Care",
    "Redwood Valley Health Network",
    "Harbor Light Health Plan",
)
_REQUEST = re.compile(
    r"request(?:ed|s|ing)\s+(?:for\s+)?(?:(?:prior\s+)?authorization\s+and\s+coverage\s+(?:of|for)\s+|coverage\s+(?:of|for)\s+"
    r"|reimbursement\s+(?:of|for)\s+|authorization\s+(?:of|for)\s+)?(.+?)\.?$",
    re.I,
)
_REASONS = {
    "medical_necessity": (
        "the requested service is not medically necessary for your condition",
        "the information we received does not show that this service is medically necessary",
    ),
    "experimental": (
        "the requested service is considered experimental or investigational for your condition",
        "the requested service has not been shown to be more effective than standard treatment and is considered experimental or investigational",
    ),
    "urgent_care": (
        "the services did not meet the definition of urgent or emergency care",
        "the visit was not considered an urgent care situation under your plan",
    ),
}
_OPENINGS = (
    "We have completed our review of the request for {service}.",
    "This letter is about the request we received for {service}.",
    "Your provider asked us to approve {service}. We have finished our review.",
)


class DemoDenial(BaseModel):
    id: str
    synthetic: bool = True
    source_key: str
    review_type: str
    insurer: str
    letter: str
    case_summary: str


def requested_service(sentence: str) -> str | None:
    m = _REQUEST.search(sentence)
    return m.group(1).strip().rstrip(".") if m else None


def render_denial(case: CaseRecord, seed: int) -> DemoDenial:
    rng = random.Random(f"{case.key}:{seed}")
    first = case.case_facts.split(". ")[0]
    service = requested_service(first) or f"{case.treatment_subcategory.lower()} services"
    insurer = rng.choice(INSURERS)
    sent = date(2025, 1, 6) + timedelta(days=rng.randrange(330))
    letter = "\n\n".join(
        [
            f"{insurer}\nUtilization Management Department\n{sent:%B %d, %Y}",
            "RE: Notice of coverage denial",
            "Dear Member,",
            rng.choice(_OPENINGS).format(service=service)
            + f" We are unable to approve it because {rng.choice(_REASONS[case.review_type])}.",
            "You have the right to appeal this decision and to ask for an Independent Medical Review "
            "through the California Department of Managed Health Care.",
            f"Sincerely,\n{insurer} Medical Director",
        ]
    )
    return DemoDenial(
        id=f"demo-{case.key}-{seed}",
        source_key=case.key,
        review_type=case.review_type,
        insurer=insurer,
        letter=letter,
        case_summary=case.case_facts,
    )


def write_demo_set(cases: list[CaseRecord], out: Path, count: int = 30) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rich = [c for c in cases if not c.thin_facts]
    for i, case in enumerate(random.Random(0).sample(rich, min(count, len(rich)))):
        d = render_denial(case, i)
        (out / f"{d.id}.json").write_text(json.dumps(d.model_dump(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    from appealai.config import get_settings
    from appealai.ingest.splits import load_split

    # Kept under data/ (not committed) until the IMR terms of use are confirmed.
    write_demo_set(load_split("audit") + load_split("val"), get_settings().data_dir / "demo")
