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


def test_model_server_downloads_a_pinned_checked_model_and_is_probed():
    docs = render()
    dep = find(docs, "Deployment", "model-server")
    spec = dep["spec"]["template"]["spec"]
    init = spec["initContainers"][0]
    script = " ".join(init["command"] + init.get("args", []))
    assert "sha256sum -c" in script
    assert "/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/" in script
    server = spec["containers"][0]
    assert server["readinessProbe"]["httpGet"]["path"] == "/health"
    assert server["resources"]["limits"]["cpu"]
    assert find(docs, "PersistentVolumeClaim", "model-cache")
    assert find(docs, "Service", "model-server")


def test_7b_profile_swaps_the_model_and_raises_memory():
    docs = render("-f", str(CHART / "values-7b.yaml"))
    spec = find(docs, "Deployment", "model-server")["spec"]["template"]["spec"]
    script = " ".join(spec["initContainers"][0]["command"] + spec["initContainers"][0].get("args", []))
    assert "00002-of-00002" in script
    assert spec["containers"][0]["resources"]["limits"]["memory"] == "7Gi"


def test_api_scales_on_cpu_between_one_and_three_and_gets_the_database_url_from_the_secret():
    docs = render()
    hpa = find(docs, "HorizontalPodAutoscaler", "api")
    assert (hpa["spec"]["minReplicas"], hpa["spec"]["maxReplicas"]) == (1, 3)
    assert hpa["spec"]["metrics"][0]["resource"]["name"] == "cpu"
    env = {
        e["name"]: e
        for e in find(docs, "Deployment", "api")["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert env["APPEALAI_DATABASE_URL"]["valueFrom"]["secretKeyRef"]["name"] == "appealai-secrets"
    assert env["APPEALAI_LLM_BASE_URL"]["value"] == "http://model-server:8080/v1"


def test_ingress_hosts_and_suspended_ingest_job():
    docs = render()
    hosts = {r["host"] for d in docs if d["kind"] == "Ingress" for r in d["spec"]["rules"]}
    assert {
        "appealai.localhost",
        "api.appealai.localhost",
        "phoenix.appealai.localhost",
        "mlflow.appealai.localhost",
    } <= hosts
    assert find(docs, "CronJob", "ingest")["spec"]["suspend"] is True
    for name in ("ui", "phoenix", "mlflow"):
        assert find(docs, "Deployment", name)


def test_pods_do_not_get_service_link_variables():
    """Services named phoenix and mlflow would otherwise inject PHOENIX_PORT=tcp://... and break those apps."""
    for doc in render():
        if doc["kind"] in {"Deployment", "StatefulSet"}:
            assert doc["spec"]["template"]["spec"].get("enableServiceLinks") is False, doc["metadata"]["name"]
        if doc["kind"] == "CronJob":
            assert doc["spec"]["jobTemplate"]["spec"]["template"]["spec"].get("enableServiceLinks") is False


def test_mlflow_runs_without_the_job_executor():
    """The job runner filled the 1Gi limit at startup and got the pod OOM killed; tracking needs no jobs."""
    mlflow = find(render(), "Deployment", "mlflow")
    container = mlflow["spec"]["template"]["spec"]["containers"][0]
    env = {e["name"]: e["value"] for e in container.get("env", [])}
    assert env.get("MLFLOW_SERVER_ENABLE_JOB_EXECUTION") == "false"


def _allowed_apps(policy: dict) -> set[str]:
    """App labels of same-namespace pods a policy lets in."""
    apps: set[str] = set()
    for rule in policy["spec"].get("ingress", []):
        for peer in rule.get("from", []):
            sel = peer.get("podSelector", {})
            if "namespaceSelector" in peer:
                continue
            apps.update(sel.get("matchLabels", {}).values())
            for expr in sel.get("matchExpressions", []):
                apps.update(expr["values"])
    return apps


def _policy_for(docs: list[dict], app: str) -> dict:
    matches = [
        d
        for d in docs
        if d["kind"] == "NetworkPolicy" and d["spec"]["podSelector"].get("matchLabels", {}).get("app") == app
    ]
    assert len(matches) == 1, f"expected one policy for {app}"
    return matches[0]


def test_namespace_denies_all_ingress_by_default():
    docs = render()
    deny = [d for d in docs if d["kind"] == "NetworkPolicy" and d["spec"]["podSelector"] == {}]
    assert len(deny) == 1
    assert deny[0]["spec"]["policyTypes"] == ["Ingress"] and not deny[0]["spec"].get("ingress")


def test_only_api_and_jobs_reach_postgres_and_the_model_server():
    docs = render()
    assert _allowed_apps(_policy_for(docs, "postgres")) == {"api", "ingest", "eval"}
    assert _allowed_apps(_policy_for(docs, "model-server")) == {"api", "eval"}


def test_ui_reaches_only_the_api_and_traefik_reaches_the_web_apps():
    docs = render()
    for app in ("postgres", "model-server", "phoenix", "mlflow"):
        assert "ui" not in _allowed_apps(_policy_for(docs, app))
    assert "ui" in _allowed_apps(_policy_for(docs, "api"))
    for app in ("api", "ui", "phoenix", "mlflow"):
        namespaces = [
            peer["namespaceSelector"]["matchLabels"]["kubernetes.io/metadata.name"]
            for rule in _policy_for(docs, app)["spec"]["ingress"]
            for peer in rule["from"]
            if "namespaceSelector" in peer
        ]
        assert "traefik" in namespaces, app


def test_network_policies_can_be_turned_off():
    assert not [d for d in render("--set", "networkPolicy.enabled=false") if d["kind"] == "NetworkPolicy"]


def _api_metric_names() -> list[str]:
    from appealai.api.metrics import Metrics

    names = [m.name for m in Metrics().registry.collect()]
    # Counters are collected without their _total suffix.
    return [n if n.endswith(("_seconds", "_per_second")) else f"{n}_total" for n in names]


METRICS = _api_metric_names()


def test_monitoring_scrapes_the_api_and_the_dashboard_covers_every_metric():
    docs = render()
    find(docs, "Deployment", "prometheus")
    find(docs, "Deployment", "grafana")
    scrape = yaml.safe_load(find(docs, "ConfigMap", "prometheus-config")["data"]["prometheus.yml"])
    targets = [t for job in scrape["scrape_configs"] for sc in job["static_configs"] for t in sc["targets"]]
    assert "api:8000" in targets
    dashboard = find(docs, "ConfigMap", "grafana-dashboards")["data"]["appealai.json"]
    for metric in METRICS:
        assert metric in dashboard, metric
    hosts = [r["host"] for r in find(docs, "Ingress", "appealai")["spec"]["rules"]]
    assert "grafana.appealai.localhost" in hosts


def test_prometheus_may_scrape_the_api_and_grafana_may_query_prometheus():
    docs = render()
    assert "prometheus" in _allowed_apps(_policy_for(docs, "api"))
    assert _allowed_apps(_policy_for(docs, "prometheus")) == {"grafana"}


def test_the_7b_profile_turns_monitoring_off():
    docs = render("-f", str(CHART / "values-7b.yaml"))
    assert not [d for d in docs if d["metadata"]["name"] in {"prometheus", "grafana"}]
    hosts = [r["host"] for r in find(docs, "Ingress", "appealai")["spec"]["rules"]]
    assert "grafana.appealai.localhost" not in hosts


def test_grafana_skips_alerting_and_has_time_to_start():
    """At 500m CPU its first start ran migrations for minutes and the alerting warm-up timed out."""
    c = find(render(), "Deployment", "grafana")["spec"]["template"]["spec"]["containers"][0]
    env = {e["name"]: e["value"] for e in c["env"]}
    assert env["GF_UNIFIED_ALERTING_ENABLED"] == "false"
    probe = c["startupProbe"]
    assert probe["failureThreshold"] * probe["periodSeconds"] >= 600


def test_eval_job_runs_the_smoke_suite_then_the_quality_gate():
    cron = find(render(), "CronJob", "eval")
    assert cron["spec"]["suspend"] is True
    pod = cron["spec"]["jobTemplate"]["spec"]["template"]
    assert pod["metadata"]["labels"]["app"] == "eval"  # the label the network policies allow
    c = pod["spec"]["containers"][0]
    script = " ".join(c["args"])
    assert "evals.run_eval --system base_rag --suite smoke" in script
    assert "--model qwen2.5-1.5b-instruct-q4_k_m.gguf" in script
    assert script.index("run_eval") < script.index("evals.check_thresholds")
    assert c["workingDir"] == "/data"
    assert pod["spec"]["enableServiceLinks"] is False


def test_model_server_prompt_cache_stays_well_under_its_memory_limit():
    """llama.cpp keeps old prompts in RAM (8 GiB by default). Past the pod limit it evicts the mapped model
    weights and generation slows about tenfold."""

    def mib(q: str) -> int:
        return int(q[:-2]) * (1024 if q.endswith("Gi") else 1)

    for values in ((), ("-f", str(CHART / "values-7b.yaml"))):
        c = find(render(*values), "Deployment", "model-server")["spec"]["template"]["spec"]["containers"][0]
        cache = int(c["args"][c["args"].index("--cache-ram") + 1])
        assert 0 <= cache <= mib(c["resources"]["limits"]["memory"]) // 8


def test_api_is_ready_only_when_its_dependencies_are():
    c = find(render(), "Deployment", "api")["spec"]["template"]["spec"]["containers"][0]
    assert c["readinessProbe"]["httpGet"]["path"] == "/readyz"
    assert c["livenessProbe"]["httpGet"]["path"] == "/healthz"


def test_gpu_profile_offloads_layers_and_asks_for_one_gpu():
    def server(*values: str) -> dict:
        return find(render(*values), "Deployment", "model-server")["spec"]["template"]["spec"]["containers"][
            0
        ]

    cpu = server()
    assert "--n-gpu-layers" not in cpu["args"]
    assert "nvidia.com/gpu" not in cpu["resources"]["limits"]

    gpu = server("-f", str(CHART / "values-gpu.yaml"))
    assert gpu["args"][gpu["args"].index("--n-gpu-layers") + 1] == "99"
    assert gpu["resources"]["limits"]["nvidia.com/gpu"] == 1
    assert "server-cuda@sha256:" in gpu["image"]
