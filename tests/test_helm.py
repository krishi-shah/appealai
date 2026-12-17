"""Renders the chart with the helm binary and checks the parts that are easy to break."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).parent.parent / "deploy" / "helm" / "appealai"

pytestmark = [
    pytest.mark.helm,
    pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed"),
]


def render(*args: str) -> list[dict]:
    out = subprocess.run(
        ["helm", "template", "appealai", str(CHART), *args], capture_output=True, text=True, check=True
    )
    return [d for d in yaml.safe_load_all(out.stdout) if d]


def find(docs: list[dict], kind: str, name: str) -> dict:
    matches = [d for d in docs if d["kind"] == kind and d["metadata"]["name"] == name]
    assert len(matches) == 1, f"expected one {kind}/{name}, found {len(matches)}"
    return matches[0]


def test_postgres_is_a_statefulset_with_storage_and_init_sql():
    docs = render()
    sts = find(docs, "StatefulSet", "postgres")
    assert sts["spec"]["volumeClaimTemplates"]
    sql = find(docs, "ConfigMap", "postgres-init")["data"]["init.sql"]
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "hnsw" in sql


def test_chart_holds_no_secret_and_password_comes_from_a_reference():
    docs = render()
    assert not [d for d in docs if d["kind"] == "Secret"]
    env = find(docs, "StatefulSet", "postgres")["spec"]["template"]["spec"]["containers"][0]["env"]
    password = next(e for e in env if e["name"] == "POSTGRES_PASSWORD")
    assert "value" not in password
    assert password["valueFrom"]["secretKeyRef"]["name"] == "appealai-secrets"


def test_every_container_has_requests_and_limits():
    for doc in render():
        if doc["kind"] not in {"Deployment", "StatefulSet", "Job"}:
            continue
        for c in doc["spec"]["template"]["spec"]["containers"]:
            assert c["resources"]["requests"]["memory"], c["name"]
            assert c["resources"]["limits"]["memory"], c["name"]
