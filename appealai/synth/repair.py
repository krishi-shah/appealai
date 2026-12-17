"""Deterministic repairs for teacher letters. Each one leaves a letter whose every claim is still checked
by the verifier; nothing here makes an unsupported claim pass."""

from appealai.agent.schemas import AppealLetter

# Characters a model writes in place of the source's own; compared as equal, never kept.
_SAME = {
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
    "−": "-",
    " ": " ",
}
MIN_CLAIMS = 3


def _normalized(text: str) -> tuple[str, list[int]]:
    """Lowercase, one kind of quote and dash, single spaces; with each output character's source index."""
    out: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        ch = _SAME.get(ch, ch)
        if ch.isspace():
            if out and out[-1] == " ":
                continue
            ch = " "
        for c in ch.lower():
            out.append(c)
            index.append(i)
    return "".join(out), index


def snap_quotes(letter: AppealLetter, evidence: dict[str, str]) -> tuple[AppealLetter, int]:
    """Replace a quote that matches its evidence except for case, spacing or quote and dash characters with
    the exact words of the evidence. Returns the letter and how many quotes changed."""
    fixed = letter.model_copy(deep=True)
    changed = 0
    for claim in fixed.claims():
        for q in claim.quotes:
            source = evidence.get(q.evidence_id)
            if source is None or q.quote in source:
                continue
            norm_source, index = _normalized(source)
            norm_quote = _normalized(q.quote)[0].strip()
            pos = norm_source.find(norm_quote) if norm_quote else -1
            if pos < 0:
                continue
            q.quote = source[index[pos] : index[pos + len(norm_quote) - 1] + 1]
            changed += 1
    return fixed, changed


def prune(letter: AppealLetter, bad_claims: list[int], min_claims: int = MIN_CLAIMS) -> AppealLetter | None:
    """The letter without the claims at bad_claims (indexes into letter.claims()), or None if fewer than
    min_claims would remain."""
    bad = set(bad_claims)
    paragraphs, i = [], 0
    for p in letter.paragraphs:
        kept = []
        for c in p.claims:
            if i not in bad:
                kept.append(c)
            i += 1
        if kept:
            paragraphs.append(p.model_copy(update={"claims": kept}))
    if sum(len(p.claims) for p in paragraphs) < min_claims:
        return None
    return AppealLetter(paragraphs=paragraphs)
