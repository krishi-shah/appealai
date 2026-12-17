SHELL := bash
CLUSTER := appealai
CTX := kind-$(CLUSTER)
NS := appealai
KUBECTL := kubectl --context $(CTX)
HELM := helm --kube-context $(CTX)
TRAEFIK_VERSION := 43.3.0
METRICS_SERVER_VERSION := 3.14.0
VALUES ?= deploy/helm/appealai/values.yaml

.PHONY: install lint format test cluster secrets deploy db-forward teardown check-leakage images

install:
	uv sync --all-groups

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy appealai evals

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest

cluster:  ## kind cluster with Traefik ingress and metrics-server
	kind get clusters | grep -qx $(CLUSTER) || kind create cluster --config deploy/kind/cluster.yaml --wait 120s
	$(HELM) upgrade --install traefik oci://ghcr.io/traefik/helm/traefik --version $(TRAEFIK_VERSION) \
		-n traefik --create-namespace -f deploy/kind/traefik-values.yaml --wait --timeout 5m
	$(HELM) upgrade --install metrics-server metrics-server --repo https://kubernetes-sigs.github.io/metrics-server/ \
		--version $(METRICS_SERVER_VERSION) -n kube-system --set 'args={--kubelet-insecure-tls}' --wait --timeout 5m

secrets:
	KUBE_CONTEXT=$(CTX) NAMESPACE=$(NS) bash scripts/create_secrets.sh

deploy: secrets  ## install or upgrade the chart
	$(HELM) upgrade --install appealai deploy/helm/appealai -n $(NS) -f $(VALUES) --wait --timeout 15m

db-forward:  ## expose Postgres on localhost:5433
	$(KUBECTL) -n $(NS) port-forward svc/postgres 5433:5432

teardown:
	kind delete cluster --name $(CLUSTER)

check-leakage:  ## fail if outcome words are left in any case facts
	uv run python -m appealai.ingest.splits check-leakage

images:  ## build the API and UI images and load them into kind
	docker build -t ghcr.io/krishi-shah/appealai-api:dev -f Dockerfile .
	docker build -t ghcr.io/krishi-shah/appealai-ui:dev -f Dockerfile.ui .
	kind load docker-image ghcr.io/krishi-shah/appealai-api:dev ghcr.io/krishi-shah/appealai-ui:dev --name $(CLUSTER)
