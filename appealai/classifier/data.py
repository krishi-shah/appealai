"""Inputs and labels for the review type classifier and the outcome predictor."""

from __future__ import annotations

from typing import Literal

from appealai.ingest.imr import REVIEW_TYPES
from appealai.ingest.splits import CaseRecord

Task = Literal["review_type", "overturn"]

REVIEW_TYPE_LABELS: list[str] = sorted(set(REVIEW_TYPES.values()))

# The 2026 release renamed diagnosis categories; map them to the names used up to 2025
# so per diagnosis results compare like with like.
DIAGNOSIS_ALIASES = {
    "Endo/Metabolic": "Endocrine/Metabolic",
    "Musculoskeletal": "Orth/Musculoskeletal",
    "Mental Behav Neur": "Mental Disorder",
    "Nervous System": "CNS/ Neuromusc Dis",
    "Skin Subcutaneous": "Skin Disorders",
    "Digest System": "Digestive System/ GI",
    "Circulatory System": "Cardiac/Circ Problem",
    "Genitourinary Sys": "GU/ Kidney Disorder",
    "Neoplasms (Tumor)": "Cancer",
    "Resp System": "Respiratory System",
    "Injury Poison Oth": "Trauma/ Injuries",
    "Infect/Parasit Dx": "Infectious Disease",
    "Disease Eye Adnexa": "Vision",
    "Malfor/Deform/Abnor": "Genetic Diseases",
    "Diseases of Blood": "Blood Related Disord",
    "Ear and Mastoid": "Ears/Nose/Throat",
    "Pregnancy Childbirth": "Pregnancy/Childbirth",
}


def normalize_diagnosis(name: str) -> str:
    return DIAGNOSIS_ALIASES.get(name, name)


def text_of(record: CaseRecord) -> str:
    """The classifiers see only the case facts, never the reviewer's reasoning."""
    return record.case_facts


def labels_of(records: list[CaseRecord], task: Task) -> list[str] | list[int]:
    if task == "review_type":
        return [str(r.review_type) for r in records]
    return [int(r.overturned) for r in records]
