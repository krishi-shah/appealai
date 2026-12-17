"""Numbers, dates and codes in a claim must appear in the evidence it cites.

Clinical text writes the same thing many ways ("10 mg" and "10mg", "two" and "2", "3/4/2022" and
"March 4, 2022"), so each side is parsed into values before comparing.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sept", "sep"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ],
        start=1,
    )
    for m in names
}
WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "thousand": 1000,
}
# "one" is too often a pronoun ("one of the drugs") to demand evidence for it in a claim.
CLAIM_WORDS_SKIPPED = {"one"}

_M = r"(?P<mon>" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?"
_DATES = [
    re.compile(r"\b(?P<m>\d{1,2})/(?P<d>\d{1,2})/(?P<y>\d{4}|\d{2})\b"),
    re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b"),
    re.compile(rf"\b{_M}\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y>\d{{4}})\b", re.I),
    re.compile(rf"\b(?P<d>\d{{1,2}})\s+{_M}\s+(?P<y>\d{{4}})\b", re.I),
    re.compile(rf"\b{_M}\s+(?:of\s+)?(?P<y>\d{{4}})\b", re.I),
    # No year: "March 4", "4 March". Tried last, so a full date keeps its year.
    re.compile(rf"\b{_M}\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b(?![/.,]?\d)", re.I),
    re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_M}\b", re.I),
]
_CODE = re.compile(r"\b[A-Za-z]+\d+[A-Za-z0-9]*(?:-[A-Za-z]*\d+[A-Za-z0-9]*)*\b")
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")
_W = "|".join(sorted(WORDS, key=len, reverse=True))
# A run of number words is one number: "two hundred", "twenty-five", "one hundred and fifty".
_WORD = re.compile(rf"\b(?:{_W})(?:(?:\s+and\s+|[\s-]+)(?:{_W}))*\b", re.I)


def _word_value(words: list[str]) -> int:
    total, current = 0, 0
    for w in words:
        if w == "hundred":
            current = max(current, 1) * 100
        elif w == "thousand":
            total, current = total + max(current, 1) * 1000, 0
        else:
            current += WORDS[w]
    return total + current


@dataclass(frozen=True)
class Mention:
    raw: str
    number: float | None = None
    decimals: int = 0
    date: tuple[int | None, int, int | None] | None = None
    code: str | None = None


def _year(y: str) -> int:
    n = int(y)
    return n if len(y) == 4 else (2000 + n if n < 50 else 1900 + n)


def mentions(text: str, *, claim_side: bool = False) -> list[Mention]:
    out: list[Mention] = []
    spans: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in spans)

    for pattern in _DATES:
        for m in pattern.finditer(text):
            if not free(*m.span()):
                continue
            g = m.groupdict()
            month = int(g["m"]) if g.get("m") else MONTHS[g["mon"].lower()]
            day = int(g["d"]) if g.get("d") else None
            if not 1 <= month <= 12 or (day is not None and not 1 <= day <= 31):
                continue
            spans.append(m.span())
            out.append(Mention(m.group(0), date=(_year(g["y"]) if g.get("y") else None, month, day)))
    for m in _CODE.finditer(text):
        if free(*m.span()) and not re.fullmatch(r"\d+(mg|mcg|g|kg|ml|mm|cm|units?)", m.group(0), re.I):
            spans.append(m.span())
            out.append(Mention(m.group(0), code=m.group(0).lower()))
    for m in _NUMBER.finditer(text):
        if free(*m.span()):
            raw = m.group(1)
            decimals = len(raw.split(".")[1]) if "." in raw else 0
            out.append(Mention(raw, number=float(raw.replace(",", "")), decimals=decimals))
    for m in _WORD.finditer(text):
        if not free(*m.span()):
            continue
        words = [w for w in re.split(r"[\s-]+", m.group(0).lower()) if w != "and"]
        if not (claim_side and words == ["one"] and "one" in CLAIM_WORDS_SKIPPED):
            out.append(Mention(m.group(0), number=float(_word_value(words))))
    return out


def _matches(claim: Mention, ev: Mention) -> bool:
    if claim.code is not None:
        return ev.code == claim.code
    if claim.date is not None:
        if ev.date is None:
            return False
        (cy, cm, cd), (ey, em, ed) = claim.date, ev.date
        # A claim may leave out the year or the day, but must not add one the evidence lacks.
        return (cy is None or cy == ey) and cm == em and (cd is None or cd == ed)
    assert claim.number is not None
    if ev.date is not None:
        return ev.date[0] is not None and claim.number == float(ev.date[0])
    if ev.number is None:
        return False
    return abs(ev.number - claim.number) <= 0.5 * 10**-claim.decimals + 1e-9


def supported(claim_text: str, sources: Sequence[str]) -> list[str]:
    """The numbers, dates and codes in claim_text that none of the sources contain."""
    evidence = [m for s in sources for m in mentions(s)]
    return [c.raw for c in mentions(claim_text, claim_side=True) if not any(_matches(c, e) for e in evidence)]
