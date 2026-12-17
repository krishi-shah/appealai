import csv

import pytest

from appealai.ingest.imr import clean_text, is_partial, load_imr

COLUMNS = [
    "ReferenceID",
    "ReportYear",
    "DiagnosisCategory",
    "DiagnosisSubCategory",
    "TreatmentCategory",
    "TreatmentSubCategory",
    "Determination",
    "Type",
    "AgeRange",
    "PatientGender",
    "IMRType",
    "DaysToReview",
    "DaysToAdopt",
    "Findings",
]
ROW = dict(
    zip(
        COLUMNS,
        [
            "MN01-1",
            "2019",
            "Cancer",
            "Breast",
            "Pharmacy",
            "Other",
            "Overturned Decision of Health Plan",
            "Medical Necessity",
            "51 to 64",
            "Female",
            "Standard",
            "1",
            "2",
            "Some findings.",
        ],
        strict=True,
    )
)


@pytest.fixture
def write(tmp_path):
    def _write(*changes: dict):
        path = tmp_path / "imr.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, COLUMNS)
            w.writeheader()
            w.writerows({**ROW, **c} for c in changes)
        return path

    return _write


def test_fields_are_mapped(write):
    [c] = load_imr(write({}))
    assert (c.key, c.report_year, c.review_type, c.overturned) == ("MN01-1", 2019, "medical_necessity", True)
    assert c.partially_overturned is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Medical Necessity", "medical_necessity"),
        ("Experimental/Investigational", "experimental"),
        ("Urgent Care", "urgent_care"),
    ],
)
def test_review_types(write, raw, expected):
    assert load_imr(write({"Type": raw}))[0].review_type == expected


@pytest.mark.parametrize("change", [{"Type": "New type"}, {"Determination": "Withdrawn"}])
def test_unknown_labels_raise(write, change):
    with pytest.raises(ValueError, match="MN01-1"):
        load_imr(write(change))


def test_exact_duplicate_rows_are_dropped_and_conflicting_ids_get_their_own_key(write):
    cases = load_imr(write({}, {}, {"Findings": "Other findings."}))
    assert [c.key for c in cases] == ["MN01-1", "MN01-1#2"]


def test_clean_text():
    assert clean_text("plan&#8217;s") == "plan's"
    assert clean_text("the plan\u2019s \u201cbest\u201d\u00a0option") == 'the plan\'s "best" option'
    assert clean_text("C6\u20137,  non\u2011union\n\tok") == "C6-7, non-union ok"
    assert clean_text("\ufb01brosis 24 kg/m\u00b2") == "fibrosis 24 kg/m\u00b2"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the Health Plan's denial should be partially overturned.", True),
        ("a portion of the requested services is medically necessary", True),
        ("She attended a partial hospitalization program.", False),
    ],
)
def test_partial(text, expected):
    assert is_partial(text) is expected
