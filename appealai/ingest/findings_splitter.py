"""Separate what was known about a case from what the reviewer concluded.

IMR findings mix both, often in alternating sentences, so each sentence is labeled on its own. Anything the
rules cannot place counts as reasoning: losing a fact is safer than leaking the answer into the model input.
"""

import re

from pydantic import BaseModel

THIN_FACTS_WORDS = 25

_CREDENTIALS = re.compile(r"Credentials\s*/\s*Qualifications?\s*:.*$", re.I | re.S)
_HEADERS = re.compile(
    r"(Nature of Statutory Criteria\s*/\s*Case Summary|Case Summary|Final Results?|Findings|(?:Physician|Reviewer) (?:#\s*)?\d)\s*:\s*",
    re.I,
)
_HEADER_BOILERPLATE = re.compile(
    r"Findings\s*:\s*[^.:]{0,60}reviewers? found that (?=Nature of Statutory Criteria)", re.I
)
_FOUND_THAT = re.compile(
    r"^[^.]{0,60}\breviewers?\b[^.]{0,20}\b(found|determined|noted|concluded|indicated) that,?\s+", re.I
)

# Lookbehinds run just after the period, so each one includes it.
_ABBREVIATIONS = "".join(
    rf"(?<!\b{a}\.)"
    for a in ("Dr", "Mr", "Ms", "Mrs", "vs", "al", "No", "St", "approx", "[A-Z]", r"e\.g", r"i\.e", r"U\.S")
)
_SENTENCE_END = re.compile(_ABBREVIATIONS + r"(?:(?<=[.!?])|(?<=[.!?]\"))\s+(?=[\"'(]?[A-Z0-9])")
_MISSING_SPACE = re.compile(r"(?<=[a-z0-9)\]])(\.\"?)(?=[A-Z][a-z]|A )")
_UNENDED_HEADER = re.compile(r"(?<=[\w)])(?=\s+(?:Findings|Final Results?)\s*:)")

_PLAN = r"(health )?(plan|insurer|insurance company)"
_PLAN_DENIED = re.compile(
    rf"\b{_PLAN}\b[^.]{{0,40}}\b(denied|denies|deny|stated|indicated|reported|approved|authorized)\b"
    rf"|\bdenied by the {_PLAN}\b",
    re.I,
)
_REQUEST = re.compile(
    r"\b(has|have|had|is|are|was|were) (also )?request(ed|ing)\b|\b(enrollee|patient|member|parents?) request(ed|s)\b",
    re.I,
)

_LEAK = re.compile(
    r"\boverturn\w*|\bupheld\b|\buphold\w*|\bshould be\b"
    r"|\breviewers?\b[^.]{0,40}\b(found|find|determined|concluded|agreed?)\b",
    re.I,
)
_NECESSITY = re.compile(r"\bmedical(ly)? (necess\w+|indicated|appropriate)", re.I)

_PROVIDER_ADVICE = re.compile(
    r"\b(provider|physician|doctor|surgeon|specialist|oncologist|therapist)s?\b[^.]{0,30}\brecommended\b",
    re.I,
)
_REASONING = re.compile(
    r"""\b(
      therefore | thus | hence | consequently | accordingly | as\ such | all\ told | overall | in\ conclusion
    | in\ summary | in\ light\ of | based\ (up)?on | given | for\ (these|this|the|all)\ [^.]{0,20}reasons? | because\ of\ this
    | literature | stud(y|ies) | clinical\ trials? | randomi[sz]ed | meta-analys\w+ | et\ al | colleagues
    | researchers? | authors? | guidelines? | consensus | evidence | peer-reviewed | recommend\w* | standard\ of\ care
    | standard\ (therapy|treatment) | according\ to\ the\ (american|national|literature)
    | medical(ly)?\ (necess\w+|indicated|appropriate) | necessity | necessary | appropriate\w* | inappropriate\w*
    | (is|was|are|were|be|been)\ (not\ )?(clearly\ )?(indicated|warranted|justified|supported|beneficial|effective)
    | warrant\w* | justif\w+ | reasonabl[ey] | (more|less)\ beneficial | superior | efficac\w+ | effectiveness
    | (un)?likely | would | should | could | may | might | cannot | can\ be | must
    | (does|do|did)\ not\ (meet|support|demonstrate|indicate|require|document|establish|provide|show|appear|describe|contain|reveal|suggest|reflect|include|justify)
    | (no|not|without|lacks?|lacking|lack\ of|absence\ of)\ (\w+\ ){0,2}(documentation|documented|evidence|indication|records?|information)
    | insufficient | sufficient\w* | (un)?clear(ly)? | support(s|ed|ing)?\ (the|that|a|this|its|use|for|coverage)
    | meets? | met | satisf\w+ | criteri(a|on) | prudent\ layperson | candidate | consistent\ with | alternatives?
    | fda | investigational | experimental | reviewers? | independent\ medical\ review
    | needs?\ (for|to|of) | needed | required? | requires | qualif\w+ | rationale | benefit(s|ed)?\ from
    | will | utility | convenience | suggest\w* | appears? | proven | expected\ to
    | (individual|each|any|every|most|many|all)\ (patient|child|member)
    | risk\ of | at\ (high|increased|significant)\ risk | important | importance | essential | crucial | critical
    | optimal | best | preferred | imperative | unfortunately | compelling | safe(ly)?\ (and|be|treated|managed)
    )\b""",
    re.I | re.X,
)
_CASE_SUBJECT = re.compile(
    r"\b(patient|enrollee|member|claimant|insured|he|she|his|her|him|infant|child|provider)\b", re.I
)


class SplitFindings(BaseModel):
    case_facts: str
    reviewer_reasoning: str
    thin_facts: bool


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(_MISSING_SPACE.sub(r"\1 ", text)) if s.strip()]


def find_leaks(text: str) -> list[str]:
    """Words in case facts that give away the decision. Empty means clean."""
    leaks: list[str] = []
    for s in sentences(text):
        leaks += [m.group(0) for m in _LEAK.finditer(s)]
        if not _PLAN_DENIED.search(s):
            leaks += [m.group(0) for m in _NECESSITY.finditer(s)]
    return leaks


def _is_fact(sentence: str, position: int) -> bool:
    if find_leaks(sentence):
        return False
    if _PLAN_DENIED.search(sentence):
        return True
    reasoning = _REASONING.search(sentence) and not _PROVIDER_ADVICE.search(sentence)
    if (
        position < 2
        and _REQUEST.search(sentence)
        and not re.match(r"(thus|therefore|given|based)\b", sentence, re.I)
    ):
        return True
    return bool(not reasoning and _CASE_SUBJECT.search(sentence))


def split_findings(findings: str) -> SplitFindings:
    text = _CREDENTIALS.sub("", findings)
    text = _HEADER_BOILERPLATE.sub("", text)
    text = _UNENDED_HEADER.sub(".", text)
    text = " ".join(_HEADERS.sub(" ", _MISSING_SPACE.sub(r"\1 ", text)).split())

    facts: list[str] = []
    reasoning: list[str] = []
    for i, sentence in enumerate(sentences(text)):
        body = _FOUND_THAT.sub("", sentence)
        body = body[:1].upper() + body[1:]
        if _is_fact(body, i):
            facts.append(body)
        else:
            reasoning.append(sentence)
    case_facts = " ".join(facts)
    return SplitFindings(
        case_facts=case_facts,
        reviewer_reasoning=" ".join(reasoning),
        thin_facts=len(case_facts.split()) < THIN_FACTS_WORDS,
    )
