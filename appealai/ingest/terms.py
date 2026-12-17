"""Search terms for PubMed and openFDA, taken from the training split only.

Building the corpus from validation or test cases would tune retrieval to the cases it is scored on.
"""

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Protocol

from appealai.config import Settings

_DRUG = re.compile(
    r"\b(?:for|of|medications?|drug|prescription)\s+(?:the\s+)?(?:medications?\s+|brand[- ]name\s+)?([A-Z][a-zA-Z\-]{3,})"
)
NOT_DRUGS = frozenset(
    {
        "Lyme",
        "ADHD",
        "Crohn",
        "Crohns",
        "Alzheimer",
        "Parkinson",
        "Medicare",
        "Medi-Cal",
        "Health",
        "Plan",
        "Type",
    }
)
# IMR subcategory names are abbreviated; spell out the common ones so they match article text.
EXPANSIONS = {
    "rtc": "residential treatment",
    "appld behav analysis": "applied behavior analysis",
    "tms": "transcranial magnetic stimulation",
    "radiofreq ablat": "radiofrequency ablation",
    "viscosupp injection": "viscosupplementation",
    "artificial disc repl": "artificial disc replacement",
    "inpt admission": "inpatient admission",
    "intensive outpt prog": "intensive outpatient program",
    "partial hospital": "partial hospitalization",
}
VAGUE = re.compile(r"^(other|non-fda approved use|formulary v non form|.*\brx|tx for .*|n/a|unknown)$", re.I)


class HasTreatment(Protocol):
    case_facts: str
    treatment_category: str
    treatment_subcategory: str


def candidate_drug_names(cases: Iterable[HasTreatment], min_cases: int = 5) -> list[str]:
    counts = Counter(
        name for c in cases if c.treatment_category == "Pharmacy" for name in set(_DRUG.findall(c.case_facts))
    )
    return [n for n, k in counts.most_common() if k >= min_cases and n not in NOT_DRUGS]


def treatment_terms(cases: Iterable[HasTreatment]) -> list[str]:
    subs = Counter(c.treatment_subcategory.strip().lower() for c in cases)
    terms = (EXPANSIONS.get(s, s) for s, _ in subs.most_common())
    return list(dict.fromkeys(t for t in terms if t and "/" not in t and not VAGUE.match(t)))


def _train(settings: Settings) -> Sequence[HasTreatment]:
    from appealai.ingest.splits import load_split

    return load_split("train", settings)


def drug_names(settings: Settings) -> list[str]:
    return candidate_drug_names(_train(settings))


def pubmed_terms(settings: Settings) -> list[str]:
    train = _train(settings)
    return list(dict.fromkeys(treatment_terms(train) + [n.lower() for n in candidate_drug_names(train)]))
