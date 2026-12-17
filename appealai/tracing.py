"""OpenTelemetry traces, sent to Phoenix when APPEALAI_OTLP_ENDPOINT is set. Without it, spans are no-ops.

Spans carry step names and timings only, never the letter or case text."""

import os

from opentelemetry import trace

tracer = trace.get_tracer("appealai")


def setup_tracing() -> None:
    endpoint = os.environ.get("APPEALAI_OTLP_ENDPOINT")
    if not endpoint:
        return
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": "appealai-api"}))
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces"))
    )
    trace.set_tracer_provider(provider)
