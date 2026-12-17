import json

from appealai.agent.budget import OUTPUT_TOKENS
from appealai.agent.schemas import LIMITS, letter_schema


def _claim(schema):
    para = schema["$defs"]["Paragraph"]["properties"]["claims"]
    return para, schema["$defs"]["Claim"]


def test_ids_are_limited_to_the_evidence_actually_given():
    s = letter_schema(["R1", "E2", "E1"], ["NCD_1_C1"])
    _, claim = _claim(s)
    assert claim["properties"]["evidence_ids"]["items"]["enum"] == ["E1", "E2", "R1"]
    assert s["$defs"]["Quote"]["properties"]["evidence_id"]["enum"] == ["E1", "E2", "R1"]
    assert claim["properties"]["criterion_ids"]["items"]["enum"] == ["NCD_1_C1"]


def test_no_criteria_means_no_criterion_ids_can_be_written():
    _, claim = _claim(letter_schema(["R1"], []))
    assert claim["properties"]["criterion_ids"]["maxItems"] == 0


def test_every_list_and_string_is_bounded():
    s = letter_schema(["R1"], [])
    para, claim = _claim(s)
    assert s["properties"]["paragraphs"]["maxItems"] == LIMITS["paragraphs"]
    assert para["maxItems"] == LIMITS["claims"]
    props = claim["properties"]
    assert props["text"]["maxLength"] == LIMITS["text_chars"]
    assert (
        props["evidence_ids"]["minItems"] == 1 and props["evidence_ids"]["maxItems"] == LIMITS["evidence_ids"]
    )
    assert props["quotes"]["minItems"] == 1 and props["quotes"]["maxItems"] == LIMITS["quotes"]
    q = s["$defs"]["Quote"]["properties"]["quote"]
    assert q["minLength"] == 15 and q["maxLength"] == LIMITS["quote_chars"]
    assert set(claim["required"]) == {"text", "evidence_ids", "quotes", "criterion_ids"}


def test_the_largest_allowed_letter_fits_the_output_budget():
    """Compact JSON at 3.5 characters per token must fit, so a bounded letter cannot run out of tokens."""
    ids = [f"E{i}" for i in range(10, 13)]
    crit = [f"NCD_220.6_C{i}" for i in range(3)]
    claim = {
        "text": "x" * LIMITS["text_chars"],
        "evidence_ids": ids[: LIMITS["evidence_ids"]],
        "quotes": [{"evidence_id": "E10", "quote": "q" * LIMITS["quote_chars"]}] * LIMITS["quotes"],
        "criterion_ids": crit[: LIMITS["criterion_ids"]],
    }
    letter = {"paragraphs": [{"claims": [claim] * LIMITS["claims"]}] * LIMITS["paragraphs"]}
    assert len(json.dumps(letter)) <= OUTPUT_TOKENS * 3.5
