#!/usr/bin/env bash
# Creates the appealai-secrets Secret from .env. Prints no secret values.
set -euo pipefail
ctx="${KUBE_CONTEXT:-kind-appealai}"
ns="${NAMESPACE:-appealai}"
[ -f .env ] || { echo "Missing .env. Run: cp .env.example .env, then set POSTGRES_PASSWORD." >&2; exit 1; }

read_env() { sed -n "s/^$1=//p" .env | tail -n 1 | tr -d '\r'; }
pw="$(read_env POSTGRES_PASSWORD)"
if [ -z "$pw" ] || [ "$pw" = "change-me" ]; then
  echo "Set POSTGRES_PASSWORD in .env to your own value first." >&2
  exit 1
fi
# The password goes into a URL, so only allow characters that need no escaping.
case "$pw" in *[!A-Za-z0-9_-]*) echo "POSTGRES_PASSWORD may only use letters, digits, _ and -." >&2; exit 1 ;; esac

kubectl --context "$ctx" create namespace "$ns" --dry-run=client -o yaml | kubectl --context "$ctx" apply -f - >/dev/null
# Sent on stdin so the values never show up in the process list.
kubectl --context "$ctx" -n "$ns" apply -f - <<YAML
apiVersion: v1
kind: Secret
metadata:
  name: appealai-secrets
stringData:
  POSTGRES_PASSWORD: "$pw"
  APPEALAI_DATABASE_URL: "postgresql+psycopg://appealai:$pw@postgres:5432/appealai"
YAML
