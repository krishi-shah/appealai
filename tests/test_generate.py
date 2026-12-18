import json

from appealai.agent.llm import DraftError
from appealai.agent.schemas import AppealLetter
from appealai.synth.examples import WriterExample
from appealai.synth.generate import rewrite, run, teacher_messages

POLICY = "Coverage applies when conservative therapy for at least six weeks has failed to relieve pain."
FACT = "The patient completed eight weeks of physical therapy without relief."
WON = "Surgery was found necessary once physical therapy had failed to help."


def example(key="K1") -> WriterExample:
    return WriterExample(
        key=key,
        report_year=2019,
        review_type="medical_necessity",
        messages=[{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "USER PROMPT"}],
        evidence={
            "P1": {"id": "P1", "kind": "P", "text": POLICY, "source": {}, "criterion_id": None},
            "R1": {"id": "R1", "kind": "R", "text": FACT, "source": {}, "criterion_id": None},
            "W1": {"id": "W1", "kind": "W", "text": WON, "source": {}, "criterion_id": None},
        },
        required_criteria=[],
        source_reasoning="The reviewer found that therapy had failed, so surgery is medically necessary.",
    )


def letter(quote: str) -> AppealLetter:
    return AppealLetter.model_validate(
        {
            "paragraphs": [
                {
                    "claims": [
                        {
                            "text": "Conservative therapy failed, which the policy requires before surgery.",
                            "evidence_ids": ["P1", "R1"],
                            "quotes": [
                                {"evidence_id": "P1", "quote": quote},
                                {"evidence_id": "R1", "quote": "eight weeks of physical therapy"},
                            ],
                        }
                    ]
                },
                {
                    "claims": [
                        {
                            "text": "The patient completed eight weeks of therapy.",
                            "evidence_ids": ["R1"],
                            "quotes": [
                                {"evidence_id": "R1", "quote": "completed eight weeks of physical therapy"}
                            ],
                        },
                        {
                            "text": "Therapy did not relieve the pain.",
                            "evidence_ids": ["R1"],
                            "quotes": [{"evidence_id": "R1", "quote": "physical therapy without relief"}],
                        },
                    ]
                },
            ]
        }
    )


def short_letter() -> AppealLetter:
    one = letter("conservative therapy for at least six weeks")
    return AppealLetter.model_validate({"paragraphs": [one.paragraphs[0].model_dump()]})


def letter_without_policy_or_medical_evidence() -> AppealLetter:
    full = letter("conservative therapy for at least six weeks")
    claims = [c.model_dump() for c in full.paragraphs[1].claims]
    claims.append(
        {
            "text": "Surgery has been found necessary when therapy fails.",
            "evidence_ids": ["W1"],
            "quotes": [{"evidence_id": "W1", "quote": "physical therapy had failed to help"}],
        }
    )
    return AppealLetter.model_validate({"paragraphs": [{"claims": claims}]})


class Teacher:
    def __init__(self, *outputs):
        self.outputs, self.seen = list(outputs), []

    def structured(self, messages, schema, json_schema=None):
        self.seen.append((messages, json_schema))
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def test_teacher_sees_the_student_prompt_plus_the_reasoning_and_the_student_prompt_is_unchanged():
    ex = example()
    msgs = teacher_messages(ex)
    assert msgs[0] == ex.messages[0]
    assert msgs[1]["content"].startswith("USER PROMPT")
    assert ex.source_reasoning in msgs[1]["content"]
    assert ex.messages[1]["content"] == "USER PROMPT"


def test_a_verified_letter_is_kept_as_a_training_conversation():
    teacher = Teacher(letter("conservative therapy for at least six weeks"))
    out = rewrite(example(), teacher)
    assert out["passed"] is True and out["problems"] == []
    assert out["messages"][:2] == example().messages
    assert out["messages"][2]["role"] == "assistant"
    assert AppealLetter.model_validate_json(out["messages"][2]["content"]) == letter(
        "conservative therapy for at least six weeks"
    )
    schema = teacher.seen[0][1]
    assert "P1" in json.dumps(schema) and "R1" in json.dumps(schema)


def test_a_letter_that_still_fails_after_a_retry_is_dropped_but_saved_for_diagnosis():
    bad = letter("conservative therapy for at least ten weeks")
    teacher = Teacher(bad, bad)
    out = rewrite(example(), teacher)
    assert out["passed"] is False
    assert "quote_mismatch" in out["problems"]
    assert "messages" not in out
    assert AppealLetter.model_validate_json(out["letter"]) == bad
    retry_prompt = teacher.seen[1][0][-1]["content"]
    assert "failed these checks" in retry_prompt and "ten weeks" in retry_prompt


def test_a_retry_that_fixes_the_letter_is_kept():
    good = letter("conservative therapy for at least six weeks")
    out = rewrite(example(), Teacher(letter("conservative therapy for at least ten weeks"), good))
    assert out["passed"] is True
    assert out["repairs"] == ["retry"]


def test_quotes_that_differ_only_in_case_spacing_or_quote_marks_are_snapped_to_the_source():
    from appealai.synth.repair import snap_quotes

    ev = {"P1": "The plan\u2019s policy:  Coverage applies when therapy \u2014 six weeks \u2014 failed."}
    fixed, n = snap_quotes(
        AppealLetter.model_validate(
            {
                "paragraphs": [
                    {
                        "claims": [
                            {
                                "text": "t",
                                "evidence_ids": ["P1"],
                                "quotes": [
                                    {"evidence_id": "P1", "quote": "the PLAN's policy: coverage applies"},
                                    {"evidence_id": "P1", "quote": "therapy - six weeks - failed"},
                                ],
                            }
                        ]
                    }
                ]
            }
        ),
        ev,
    )
    quotes = [q.quote for q in fixed.claims()[0].quotes]
    assert quotes == ["The plan\u2019s policy:  Coverage applies", "therapy \u2014 six weeks \u2014 failed"]
    assert n == 2
    assert all(q in ev["P1"] for q in quotes)


def test_a_quote_with_different_words_is_not_snapped():
    from appealai.synth.repair import snap_quotes

    original = letter("conservative therapy for at least ten weeks")
    fixed, n = snap_quotes(original, {"P1": POLICY, "R1": FACT})
    assert n == 0 and fixed == original


def test_failing_claims_are_dropped_and_the_rest_kept_when_enough_remain():
    from appealai.synth.repair import prune

    good = letter("conservative therapy for at least six weeks").claims()[0]
    bad = letter("conservative therapy for at least ten weeks").claims()[0]
    mixed = AppealLetter.model_validate(
        {
            "paragraphs": [
                {"claims": [good.model_dump(), bad.model_dump()]},
                {"claims": [good.model_dump(), good.model_dump()]},
            ]
        }
    )
    pruned = prune(mixed, [1])
    assert [len(p.claims) for p in pruned.paragraphs] == [1, 2]
    assert prune(mixed, [0, 1, 2]) is None  # fewer than three claims would be left


def test_invalid_teacher_output_is_recorded_not_raised():
    out = rewrite(example(), Teacher(DraftError("truncated"), DraftError("truncated")))
    assert out["passed"] is False
    assert out["problems"] == ["invalid_output"]


def test_a_rerun_skips_finished_keys_and_appends_the_rest(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(
        "\n".join(example(k).model_dump_json() for k in ("A", "B", "C")) + "\n", encoding="utf-8"
    )
    out = tmp_path / "rewrites.jsonl"
    good = letter("conservative therapy for at least six weeks")

    run(pairs, out, Teacher(good, good), limit=2, workers=1)
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    run(pairs, out, Teacher(good), limit=None, workers=1)

    keys = [json.loads(line)["key"] for line in out.read_text(encoding="utf-8").splitlines()]
    assert sorted(keys) == ["A", "B", "C"]


def test_a_letter_with_fewer_than_three_claims_is_retried_then_dropped():
    teacher = Teacher(short_letter(), short_letter())
    out = rewrite(example(), teacher)
    assert out["passed"] is False
    assert out["problems"] == ["too_few_claims"]
    assert "at least 3 claims" in teacher.seen[1][0][-1]["content"]


def test_a_letter_citing_no_policy_or_medical_evidence_is_dropped_when_some_was_offered():
    out = rewrite(example(), Teacher(letter_without_policy_or_medical_evidence(), short_letter()))
    assert out["passed"] is False
    assert out["problems"] == ["too_few_claims"]
    first = rewrite(
        example(),
        Teacher(letter_without_policy_or_medical_evidence(), letter_without_policy_or_medical_evidence()),
    )
    assert first["problems"] == ["no_policy_or_medical_evidence"]


def test_the_policy_rule_is_skipped_when_the_prompt_offered_no_policy_or_medical_evidence():
    ex = example()
    ex.evidence["W2"] = ex.evidence.pop("P1") | {"id": "W2", "kind": "W"}
    only_won = AppealLetter.model_validate_json(
        letter("conservative therapy for at least six weeks").model_dump_json().replace("P1", "W2")
    )
    out = rewrite(ex, Teacher(only_won))
    assert out["passed"] is True
