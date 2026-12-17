"""Quality gate: fail when the smoke eval falls below evals/thresholds.yaml.

python -m evals.check_thresholds            # reads reports/results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml

THRESHOLDS_FILE = Path(__file__).parent / "thresholds.yaml"
GATED = ("citation_validity", "first_draft_pass_rate")


def check(results: dict[str, Any], thresholds: dict[str, Any]) -> list[str]:
    suite, system = thresholds["suite"], thresholds["system"]
    entry = results.get(suite, {}).get(system)
    if entry is None:
        return [f"no results for system {system} on suite {suite}"]
    failures = []
    for metric in GATED:
        m = entry["metrics"].get(metric)
        if m is None:
            failures.append(f"{metric}: no value")
        elif m["value"] < thresholds[metric]:
            failures.append(f"{metric}: {m['value']:.2f} is below the threshold {thresholds[metric]:.2f}")
    return failures


def main() -> None:
    results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("reports/results.json")
    thresholds = yaml.safe_load(THRESHOLDS_FILE.read_text(encoding="utf-8"))
    failures = check(json.loads(results_path.read_text(encoding="utf-8")), thresholds)
    for f in failures:
        print(f"FAIL {f}")
    if failures:
        sys.exit(1)
    print("quality gate passed")


if __name__ == "__main__":
    main()
