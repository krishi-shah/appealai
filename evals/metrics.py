"""Deterministic writer metrics: one row per case, then pooled over cases with bootstrap intervals.

Claim level rates (citation validity, unsupported claims) pool claims across letters; their
intervals resample cases, since claims in one letter are not independent.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from appealai.agent.graph import AppealResult

INVALID_CITATION = {"missing_evidence", "quote_mismatch"}
UNSUPPORTED = {"no_citation", "unsupported_number"}


def case_row(key: str, result: AppealResult, tokens_per_second: float | None) -> dict[str, Any]:
    claims = result.letter.claims() if result.letter else []
    by_claim: dict[int, set[str]] = defaultdict(set)
    for p in result.verification.problems:
        if p.claim_index is not None:
            by_claim[p.claim_index].add(p.code)
    return {
        "key": key,
        "produced": result.letter is not None,
        "claims": len(claims),
        "valid_citation_claims": sum(
            1 for i, c in enumerate(claims) if c.evidence_ids and not by_claim[i] & INVALID_CITATION
        ),
        "unsupported_claims": sum(1 for i in range(len(claims)) if by_claim[i] & UNSUPPORTED),
        "criteria_required": len(result.verification.criteria_required),
        "criteria_covered": len(result.verification.criteria_covered),
        "first_draft_pass": result.verification.passed and result.drafts == 1,
        "passed": result.verification.passed,
        "drafts": result.drafts,
        "latency_s": float(sum(result.timings.values())),
        "tokens_per_second": tokens_per_second,
        "problem_codes": dict(Counter(p.code for p in result.verification.problems)),
    }


def _ratio(rows: Sequence[dict[str, Any]], num: str, den: str) -> float | None:
    d = sum(r[den] for r in rows)
    return sum(r[num] for r in rows) / d if d else None


def _mean(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    return float(np.mean([float(r[key]) for r in rows])) if rows else None


def _with_ci(rows: Sequence[dict[str, Any]], fn: Any, n_boot: int, seed: int) -> dict[str, Any] | None:
    value = fn(rows)
    if value is None:
        return None
    out: dict[str, Any] = {"value": value}
    if n_boot:
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(rows), len(rows))
            v = fn([rows[i] for i in idx])
            if v is not None:
                samples.append(v)
        out["ci"] = [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]
    return out


def aggregate(rows: Sequence[dict[str, Any]], n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    latencies = [r["latency_s"] for r in rows]
    speeds = [r["tokens_per_second"] for r in rows if r["tokens_per_second"] is not None]
    codes: Counter[str] = Counter()
    for r in rows:
        codes.update(r["problem_codes"])
    return {
        "n_cases": len(rows),
        "letters_produced": _mean(rows, "produced"),
        "citation_validity": _with_ci(
            rows, lambda rs: _ratio(rs, "valid_citation_claims", "claims"), n_boot, seed
        ),
        "unsupported_claim_rate": _with_ci(
            rows, lambda rs: _ratio(rs, "unsupported_claims", "claims"), n_boot, seed
        ),
        "criteria_coverage": _with_ci(
            rows, lambda rs: _ratio(rs, "criteria_covered", "criteria_required"), n_boot, seed
        ),
        "first_draft_pass_rate": _with_ci(rows, lambda rs: _mean(rs, "first_draft_pass"), n_boot, seed),
        "verifier_pass_rate": _with_ci(rows, lambda rs: _mean(rs, "passed"), n_boot, seed),
        "bertscore_f1": _with_ci(rows, lambda rs: _mean(rs, "bertscore_f1"), n_boot, seed)
        if rows and all("bertscore_f1" in r for r in rows)
        else None,
        "latency_p50_s": float(np.percentile(latencies, 50)) if rows else None,
        "latency_p95_s": float(np.percentile(latencies, 95)) if rows else None,
        "tokens_per_second_mean": float(np.mean(speeds)) if speeds else None,
        "problem_codes": dict(codes.most_common()),
    }
