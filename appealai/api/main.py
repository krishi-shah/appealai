"""HTTP API: draft an appeal, as one response or as a stream of steps."""

import json
import re
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import generate_latest
from pydantic import BaseModel

from appealai.agent.graph import AppealResult, Deps, run_appeal, stream_appeal
from appealai.api.metrics import Metrics
from appealai.config import get_settings

DISCLAIMER = "Research demo. This is not medical, legal or insurance advice."
_DENIAL_WORDS = re.compile(
    r"\b(den(y|ied|ial|ies)|not (be )?(approved|covered|authorized)|unable to (approve|cover|authorize)"
    r"|not medically necessary|experimental|investigational|adverse (benefit )?determination)\b",
    re.I,
)


class AppealRequest(BaseModel):
    denial_letter: str
    case_summary: str


class InputRejected(HTTPException):
    def __init__(self, reason: str, detail: str):
        super().__init__(422, detail)
        self.reason = reason


def check_input(req: AppealRequest, max_chars: int) -> None:
    if not req.denial_letter.strip():
        raise InputRejected("empty", "The denial letter is empty.")
    if not req.case_summary.strip():
        raise InputRejected("empty", "The case summary is empty.")
    for name, text in (("denial letter", req.denial_letter), ("case summary", req.case_summary)):
        if len(text) > max_chars:
            raise InputRejected(
                "too_long",
                f"The {name} is too long ({len(text):,} characters; the limit is {max_chars:,}). Shorten it.",
            )
    if not _DENIAL_WORDS.search(req.denial_letter):
        raise InputRejected(
            "not_a_denial", "The text does not look like a denial letter: it never says the claim was denied."
        )


def failure(e: Exception) -> tuple[int, str] | None:
    """Status and plain message for a dependency failure, or None if e is not one."""
    if isinstance(e, httpx.TimeoutException):
        return 504, "The model server took too long to answer. Try again in a minute."
    if isinstance(e, httpx.TransportError | httpx.HTTPStatusError):
        return 503, f"The model server is not reachable: {e.__class__.__name__}"
    if isinstance(e, psycopg.Error):
        return 503, f"The evidence database is not reachable: {e.__class__.__name__}"
    return None


def create_app(
    deps_factory: Callable[[], Deps],
    max_input_chars: int | None = None,
    readiness: Callable[[], dict[str, bool]] | None = None,
) -> FastAPI:
    app = FastAPI(title="AppealAI", description=DISCLAIMER)
    metrics = Metrics()
    limit = max_input_chars or get_settings().max_input_chars

    def validate(req: AppealRequest) -> None:
        try:
            check_input(req, limit)
        except InputRejected as e:
            metrics.rejected_inputs.labels(e.reason).inc()
            raise

    def record(result: AppealResult, deps: Deps, started: float) -> dict[str, Any]:
        metrics.latency.observe(time.perf_counter() - started)
        metrics.appeals.labels("verified" if result.verification.passed else "unverified").inc()
        for p in result.verification.problems:
            metrics.verifier_failures.labels(p.code).inc()
        tps = getattr(deps.llm, "last_usage", {}).get("predicted_per_second")
        if tps:
            metrics.tokens_per_second.set(tps)
        return {**result.model_dump(), "disclaimer": DISCLAIMER}

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        status = readiness() if readiness else {}
        return JSONResponse(status, status_code=200 if all(status.values()) else 503)

    @app.get("/metrics")
    def prometheus() -> PlainTextResponse:
        return PlainTextResponse(generate_latest(metrics.registry).decode())

    @app.post("/v1/appeals")
    def draft(req: AppealRequest) -> dict[str, Any]:
        validate(req)
        deps, started = deps_factory(), time.perf_counter()
        try:
            result = run_appeal(req.denial_letter, req.case_summary, deps)
        except Exception as e:
            if (known := failure(e)) is None:
                raise
            metrics.appeals.labels("error").inc()
            raise HTTPException(*known) from e
        return record(result, deps, started)

    @app.post("/v1/appeals/stream")
    def draft_stream(req: AppealRequest) -> StreamingResponse:
        validate(req)
        deps, started = deps_factory(), time.perf_counter()

        def events() -> Iterator[str]:
            try:
                for item in stream_appeal(req.denial_letter, req.case_summary, deps):
                    if isinstance(item, str):
                        yield f"data: {json.dumps({'type': 'step', 'step': item})}\n\n"
                    else:
                        yield f"data: {json.dumps({'type': 'result', 'result': record(item, deps, started)})}\n\n"
            except Exception as e:
                if (known := failure(e)) is None:
                    raise
                metrics.appeals.labels("error").inc()
                yield f"data: {json.dumps({'type': 'error', 'detail': known[1]})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def make_app() -> FastAPI:
    """Entry point for `uvicorn --factory appealai.api.main:make_app`."""
    from appealai.agent.runtime import build_deps
    from appealai.tracing import setup_tracing

    setup_tracing()
    settings = get_settings()
    deps = build_deps(settings)
    return create_app(lambda: deps, readiness=lambda: check_dependencies(settings))


def check_dependencies(settings: Any) -> dict[str, bool]:
    """Can the API reach Postgres and the model server right now?"""
    status = {}
    try:
        with psycopg.connect(settings.database_url, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        status["database"] = True
    except psycopg.Error:
        status["database"] = False
    try:
        root = settings.llm_base_url.rstrip("/").removesuffix("/v1")
        status["model_server"] = httpx.get(f"{root}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        status["model_server"] = False
    return status
