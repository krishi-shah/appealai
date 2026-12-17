import json

import httpx
import pytest

from appealai.agent.budget import OUTPUT_TOKENS
from appealai.agent.llm import DraftError, OpenAICompatibleClient
from appealai.agent.schemas import AppealLetter

GOOD = {
    "paragraphs": [{"claims": [{"text": "t", "evidence_ids": ["R1"], "quotes": [], "criterion_ids": []}]}]
}


def client(content: str, finish: str = "stop", seen: list | None = None) -> OpenAICompatibleClient:
    def handler(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": finish}],
                "usage": {"completion_tokens": 9},
                "timings": {"predicted_per_second": 4.5},
            },
        )

    http = httpx.Client(base_url="http://model", transport=httpx.MockTransport(handler))
    return OpenAICompatibleClient("http://model", "m", client=http)


def test_valid_output_is_parsed_and_schema_is_sent():
    seen: list = []
    c = client(json.dumps(GOOD), seen=seen)
    letter = c.structured([{"role": "user", "content": "x"}], AppealLetter)
    assert letter.claims()[0].evidence_ids == ["R1"]
    assert seen[0]["response_format"]["json_schema"]["schema"]["title"] == "AppealLetter"
    assert c.last_usage["predicted_per_second"] == 4.5


def test_invalid_json_raises_draft_error():
    with pytest.raises(DraftError, match="invalid output"):
        client("{not json").structured([], AppealLetter)


def test_output_cut_off_by_the_token_limit_raises_draft_error():
    with pytest.raises(DraftError, match="ran out of tokens"):
        client(json.dumps(GOOD)[:30], finish="length").structured([], AppealLetter)


def test_a_json_schema_override_is_sent_instead_of_the_models_own():
    seen: list = []
    c = client(json.dumps(GOOD), seen=seen)
    c.structured(
        [{"role": "user", "content": "x"}], AppealLetter, json_schema={"title": "Bounded", "type": "object"}
    )
    assert seen[0]["response_format"]["json_schema"]["schema"]["title"] == "Bounded"
    assert seen[0]["max_tokens"] == OUTPUT_TOKENS
