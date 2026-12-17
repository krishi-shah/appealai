import json

from appealai.agent.llm import DraftError
from appealai.agent.schemas import AppealLetter
from appealai.synth.examples import WriterExample
from appealai.synth.generate import rewrite, run, teacher_messages

POLICY = "Coverage applies when conservative therapy for at least six weeks has failed to relieve pain."
FACT = "The patient completed eight weeks of physical therapy without relief."


def example(key="K1") -> WriterExample:
    return WriterExample(
        key=key,
        report_year=2019,
        review_type="medical_necessity",
        messages=[{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "USER PROMPT"}],
        evidence={
            "P1": {"id": "P1", "kind": "P", "text": POLICY, "source": {}, "criterion_id": None},
            "R1": {"id": "R1", "kind": "R", "text": FACT, "source": {}, "criterion_id": None},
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
                }
            ]
        }
    )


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


def test_a_letter_that_fails_verification_is_dropped_with_its_problem_codes():
    out = rewrite(example(), Teacher(letter("conservative therapy for at least SIX weeks")))
    assert out["passed"] is False
    assert "quote_mismatch" in out["problems"]
    assert "messages" not in out


def test_invalid_teacher_output_is_recorded_not_raised():
    out = rewrite(example(), Teacher(DraftError("truncated")))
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
