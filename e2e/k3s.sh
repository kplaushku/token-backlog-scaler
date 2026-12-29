#!/usr/bin/env bash
# Runs e2e/run.sh on k3s in Docker.
set -euo pipefail
cd "$(dirname "$0")/.."

name=token-backlog-scaler-k3s
docker build --quiet --tag token-backlog-scaler:e2e . >/dev/null
docker build --quiet --tag fake-vllm:e2e --file e2e/Dockerfile . >/dev/null

trap 'docker rm --force --volumes "$name" >/dev/null' EXIT
docker run --detach --privileged --name "$name" --tmpfs /run --tmpfs /var/run rancher/k3s:v1.34.2-k3s1 \
  server --disable=traefik,metrics-server,servicelb,local-storage >/dev/null
until docker exec "$name" kubectl wait node --all --for=condition=Ready --timeout=60s >/dev/null 2>&1; do sleep 1; done
docker save token-backlog-scaler:e2e fake-vllm:e2e | docker exec --interactive "$name" ctr --namespace k8s.io images import - >/dev/null

KUBECTL="docker exec --interactive $name kubectl" e2e/run.sh
