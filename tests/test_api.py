import json

import httpx
import pytest
from fastapi.testclient import TestClient

from appealai.agent.graph import Deps
from appealai.api.main import create_app
from tests.test_graph import DENIAL, SUMMARY, FakeRetriever, ScriptedLLM, good_letter


class DownLLM:
    def structured(self, messages, schema, json_schema=None):
        raise httpx.ConnectError("connection refused")


@pytest.fixture
def make_client():
    def _make(llm=None):
        deps = Deps(llm=llm or ScriptedLLM(good_letter(), good_letter()), retriever=FakeRetriever())
        return TestClient(create_app(lambda: deps, max_input_chars=2000))

    return _make


def test_draft_returns_a_verified_letter_and_the_disclaimer(make_client):
    r = make_client().post("/v1/appeals", json={"denial_letter": DENIAL, "case_summary": SUMMARY})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verification"]["passed"] is True
    assert "[R2]" in body["letter_text"]
    assert "not medical, legal or insurance advice" in body["disclaimer"]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"denial_letter": "  ", "case_summary": SUMMARY}, "denial letter is empty"),
        ({"denial_letter": DENIAL, "case_summary": ""}, "case summary is empty"),
        (
            {"denial_letter": "Happy birthday! See you at the party.", "case_summary": SUMMARY},
            "does not look like a denial",
        ),
        ({"denial_letter": DENIAL + " x" * 1500, "case_summary": SUMMARY}, "too long"),
    ],
)
def test_bad_input_is_rejected_with_a_plain_message(make_client, payload, message):
    r = make_client().post("/v1/appeals", json=payload)
    assert r.status_code == 422
    assert message in r.json()["detail"]


def test_stream_sends_each_step_then_the_result(make_client):
    with make_client().stream(
        "POST", "/v1/appeals/stream", json={"denial_letter": DENIAL, "case_summary": SUMMARY}
    ) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    steps = [e["step"] for e in events if e["type"] == "step"]
    assert steps == ["classify", "plan", "retrieve", "draft", "verify"]
    assert events[-1]["type"] == "result"
    assert events[-1]["result"]["verification"]["passed"] is True


def test_model_server_down_gives_503(make_client):
    r = make_client(DownLLM()).post("/v1/appeals", json={"denial_letter": DENIAL, "case_summary": SUMMARY})
    assert r.status_code == 503
    assert "model server" in r.json()["detail"]


def test_health_and_metrics(make_client):
    c = make_client()
    assert c.get("/healthz").json() == {"status": "ok"}
    c.post("/v1/appeals", json={"denial_letter": DENIAL, "case_summary": SUMMARY})
    metrics = c.get("/metrics").text
    assert "appealai_appeals_total" in metrics
    assert "appealai_verifier_failures_total" in metrics


class DownRetriever(FakeRetriever):
    def search(self, *a, **k):
        import psycopg

        raise psycopg.OperationalError("connection refused")


class SlowLLM:
    def structured(self, messages, schema, json_schema=None):
        raise httpx.ReadTimeout("timed out")


def _client(llm=None, retriever=None, readiness=None):
    deps = Deps(llm=llm or ScriptedLLM(good_letter(), good_letter()), retriever=retriever or FakeRetriever())
    return TestClient(create_app(lambda: deps, max_input_chars=2000, readiness=readiness))


OK = {"denial_letter": DENIAL, "case_summary": SUMMARY}


def test_database_down_gives_503_that_names_the_database():
    r = _client(retriever=DownRetriever()).post("/v1/appeals", json=OK)
    assert r.status_code == 503
    assert "database" in r.json()["detail"]


def test_model_timeout_gives_504_not_unreachable():
    r = _client(llm=SlowLLM()).post("/v1/appeals", json=OK)
    assert r.status_code == 504
    assert "took too long" in r.json()["detail"]


def test_stream_reports_a_database_error_as_an_error_event():
    with _client(retriever=DownRetriever()).stream("POST", "/v1/appeals/stream", json=OK) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert events[-1]["type"] == "error"
    assert "database" in events[-1]["detail"]


def test_rejected_inputs_are_counted_by_reason():
    c = _client()
    c.post("/v1/appeals", json={"denial_letter": " ", "case_summary": SUMMARY})
    c.post("/v1/appeals", json={"denial_letter": "Happy birthday!", "case_summary": SUMMARY})
    c.post("/v1/appeals", json={"denial_letter": DENIAL + " x" * 1500, "case_summary": SUMMARY})
    metrics = c.get("/metrics").text
    for reason in ("empty", "not_a_denial", "too_long"):
        assert f'appealai_rejected_inputs_total{{reason="{reason}"}} 1.0' in metrics


def test_readyz_names_what_is_down():
    assert (
        _client(readiness=lambda: {"database": True, "model_server": True}).get("/readyz").status_code == 200
    )
    r = _client(readiness=lambda: {"database": True, "model_server": False}).get("/readyz")
    assert r.status_code == 503
    assert r.json() == {"database": True, "model_server": False}
