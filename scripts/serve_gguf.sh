#!/usr/bin/env bash
# Serve a local GGUF (the fine tuned writer) without uploading it anywhere: copy it into the model-cache
# volume through a short lived pod, then write a values file that points the model server at it.
# The download init container finds the file with the right hash and skips the download.
#   scripts/serve_gguf.sh data/models/appealai-sft-1.5b-q4_k_m.gguf
#   make deploy EXTRA=data/models/serve.yaml
set -euo pipefail
gguf="$1"
ctx="${KUBE_CONTEXT:-kind-appealai}"
ns="${NAMESPACE:-appealai}"
name="$(basename "$gguf")"
sha="$(sha256sum "$gguf" | cut -d' ' -f1)"
image="$(sed -n 's/^  downloaderImage: //p' deploy/helm/appealai/values.yaml)"
k() { kubectl --context "$ctx" -n "$ns" "$@"; }

k delete pod model-loader --ignore-not-found --wait >/dev/null
k run model-loader --image "$image" --restart Never --overrides '{
  "spec": {"containers": [{"name": "model-loader", "image": "'"$image"'", "command": ["sleep", "3600"],
    "volumeMounts": [{"name": "models", "mountPath": "/models"}]}],
    "volumes": [{"name": "models", "persistentVolumeClaim": {"claimName": "model-cache"}}]}}' >/dev/null
k wait --for condition=Ready pod/model-loader --timeout 120s >/dev/null
k cp "$gguf" "model-loader:/models/$name.part"
k exec model-loader -- sh -c "echo '$sha  /models/$name.part' | sha256sum -c - && mv /models/$name.part /models/$name"
k delete pod model-loader --wait >/dev/null

out="$(dirname "$gguf")/serve.yaml"
cat > "$out" <<YAML
# Written by scripts/serve_gguf.sh. The file is already in the model-cache volume.
modelServer:
  model:
    files:
      - name: $name
        sha256: $sha
YAML
echo "copied $name ($sha); now run: make deploy EXTRA=$out"
