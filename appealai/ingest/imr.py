"""California DMHC Independent Medical Review decisions."""

import csv
import html
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from appealai.config import Settings
from appealai.ingest.manifest import fetch

IMR_URL = (
    "https://data.chhs.ca.gov/dataset/b79b3447-4c10-4ae6-84e2-1076f83bb24e/resource/"
    "3340c5d7-4054-4d03-90e0-5f44290ed095/download/independent-medical-review-imr-determinations-trends.csv"
)
# The portal replaces this file over time. The frozen splits only make sense for this exact snapshot.
IMR_SHA256 = "f68951823f6ffc09566cc190d97b2808e0269a069843efe809a3f5f90d4c893b"

ReviewType = Literal["medical_necessity", "experimental", "urgent_care"]
REVIEW_TYPES: dict[str, ReviewType] = {
    "Medical Necessity": "medical_necessity",
    "Experimental/Investigational": "experimental",
    "Urgent Care": "urgent_care",
}
OVERTURNED = {"Overturned Decision of Health Plan": True, "Upheld Decision of Health Plan": False}

_CHARS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\u2026": "...",
        "\u00ad": "",
        "\u200b": "",
        "\ufeff": "",
    }
)
_PARTIAL = re.compile(
    r"partially (overturn|uph[eo]ld|medically necessary)|(overturned|upheld) in part"
    r"|portion of the (requested|disputed|denied)",
    re.I,
)


class ImrCase(BaseModel):
    key: str
    reference_id: str
    report_year: int
    diagnosis_category: str
    diagnosis_subcategory: str
    treatment_category: str
    treatment_subcategory: str
    review_type: ReviewType
    overturned: bool
    partially_overturned: bool
    age_range: str
    gender: str
    findings: str


def clean_text(text: str) -> str:
    """Decode entities, use plain quotes and dashes, and collapse whitespace."""
    return " ".join(html.unescape(text).translate(_CHARS).split())


def is_partial(text: str) -> bool:
    return bool(_PARTIAL.search(text))


def load_imr(path: Path) -> list[ImrCase]:
    cases: list[ImrCase] = []
    seen_rows: set[tuple[str, ...]] = set()
    id_count: dict[str, int] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            # Days to adopt differs between otherwise identical copies, so it does not count.
            identity = tuple(v for k, v in row.items() if not k.startswith("DaysTo"))
            if identity in seen_rows:
                continue
            seen_rows.add(identity)

            ref = row["ReferenceID"].strip()
            if row["Type"] not in REVIEW_TYPES or row["Determination"] not in OVERTURNED:
                raise ValueError(f"{ref}: unknown label {row['Type']!r} / {row['Determination']!r}")
            id_count[ref] = n = id_count.get(ref, 0) + 1
            findings = clean_text(row["Findings"])
            cases.append(
                ImrCase(
                    key=ref if n == 1 else f"{ref}#{n}",
                    reference_id=ref,
                    report_year=int(row["ReportYear"]),
                    diagnosis_category=row["DiagnosisCategory"].strip(),
                    diagnosis_subcategory=row["DiagnosisSubCategory"].strip(),
                    treatment_category=row["TreatmentCategory"].strip(),
                    treatment_subcategory=row["TreatmentSubCategory"].strip(),
                    review_type=REVIEW_TYPES[row["Type"]],
                    overturned=OVERTURNED[row["Determination"]],
                    partially_overturned=is_partial(findings),
                    age_range=row["AgeRange"].strip(),
                    gender=row["PatientGender"].strip(),
                    findings=findings,
                )
            )
    return cases


def download_imr(settings: Settings, refresh: bool = False) -> Path:
    return fetch(
        IMR_URL,
        settings.data_dir / "raw" / "imr.csv",
        license="Portal Terms of Use (see docs/licenses.md)",
        source="California DMHC, IMR Determinations Trend",
        sha256=None if refresh else IMR_SHA256,
        refresh=refresh,
    )
