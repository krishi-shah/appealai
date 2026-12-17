from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.appeals = Counter(
            "appealai_appeals_total", "Appeal requests by outcome", ["outcome"], registry=self.registry
        )
        self.rejected_inputs = Counter(
            "appealai_rejected_inputs_total",
            "Requests refused before drafting, by reason",
            ["reason"],
            registry=self.registry,
        )
        self.verifier_failures = Counter(
            "appealai_verifier_failures_total",
            "Problems found by the verifier, by code",
            ["code"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "appealai_appeal_seconds",
            "Time to draft an appeal",
            registry=self.registry,
            buckets=(5, 15, 30, 60, 120, 240, 480, 900),
        )
        self.tokens_per_second = Gauge(
            "appealai_generation_tokens_per_second",
            "Generation speed of the last draft",
            registry=self.registry,
        )
