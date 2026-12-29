#!/usr/bin/env bash
# Needs the images token-backlog-scaler:e2e and fake-vllm:e2e on the nodes.
set -euo pipefail
cd "$(dirname "$0")/.."

read -ra kubectl <<<"${KUBECTL:-kubectl}"
k() { "${kubectl[@]}" "$@"; }
say() { printf '\n%s\n' "$*"; }
fail() {
  say "FAILED: $*"
  k get pods -A || true
  k describe scaledobject,hpa || true
  k logs -n keda deploy/token-backlog-scaler --tail=60 || true
  exit 1
}
within() {
  local seconds=$1
  shift
  for _ in $(seq "$seconds"); do
    if "$@"; then return 0; fi
    sleep 1
  done
  return 1
}

say "Installing KEDA 2.21.2"
keda=$(mktemp)
curl -fsSL -o "$keda" https://github.com/kedacore/keda/releases/download/v2.21.2/keda-2.21.2.yaml
echo "92f869dfbc7f028cdde5f976dc6d3851d746783c47c2f8f68d8ff689f97c89e0  $keda" | shasum -a 256 -c - >/dev/null
k apply --server-side -f - <"$keda" >/dev/null
sed 's#ghcr.io/kplaushku/token-backlog-scaler/scaler:.*#token-backlog-scaler:e2e#' deploy/scaler.yaml | k apply -f - >/dev/null
for name in keda-operator keda-metrics-apiserver keda-admission token-backlog-scaler; do
  k rollout status -n keda "deployment/$name" --timeout=180s
done

say "Deploying the stand-in for vLLM and deploy/example.yaml, with a scale-down window of 30 seconds"
applied() { k apply -f - >/dev/null 2>&1 <"$1"; }
within 60 applied e2e/vllm.yaml || fail "KEDA did not accept e2e/vllm.yaml"
k apply -f - <deploy/example.yaml >/dev/null
k patch scaledobject vllm --type merge -p \
  '{"spec":{"advanced":{"horizontalPodAutoscalerConfig":{"behavior":{"scaleDown":{"stabilizationWindowSeconds":30}}}}}}' \
  >/dev/null
k rollout status deployment/vllm --timeout=60s
k wait scaledobject/vllm --for=condition=Ready --timeout=60s

metric() { k get hpa keda-hpa-vllm -o jsonpath='{.status.currentMetrics[0].external.current.averageValue}' 2>/dev/null; }
has_metric() { [ -n "$(metric)" ]; }
within 90 has_metric || fail "the HPA got no metric"
target=$(k get hpa keda-hpa-vllm -o jsonpath='{.spec.metrics[0].external.target.averageValue}')
[ "$target" = 700m ] || fail "the target of the HPA is $target instead of 700m"

mistakes() { k get events --field-selector involvedObject.name=mistake -o jsonpath='{range .items[*]}{.message}{"\n"}{end}'; }
explained() { [[ $(mistakes) == *"targetWaitSeconds must be a number from 1 to 3600, not 'soon'"* ]]; }
within 60 explained || fail "the events of the ScaledObject do not explain the wrong setting"
say "What the events of a ScaledObject with a wrong setting say:"
mistakes | grep targetWaitSeconds | sort -u

say "Sending 8 requests of 1,000 tokens per second for 30 seconds; a replica can process 2 per second"
k run load --image=fake-vllm:e2e --restart=Never --command -- \
  /app/.venv/bin/python -m e2e.load http://vllm:8000 8 30 >/dev/null
began=$SECONDS
most=1
printf '%8s %9s %6s %12s\n' second replicas ready "load/replica"
while :; do
  read -r wanted ready < <(k get deployment vllm -o jsonpath='{.spec.replicas} {.status.readyReplicas}{"\n"}')
  printf '%8d %9d %6d %12s\n' $((SECONDS - began)) "$wanted" "${ready:-0}" "$(metric)"
  if ((wanted > most)); then most=$wanted; fi
  if ((most > 1 && wanted == 1)); then break; fi
  if ((SECONDS - began > 280)); then fail "after 280 seconds there are still $wanted replicas, at most there were $most"; fi
  sleep 10
done
((most >= 3)) || fail "at most $most replicas, where the load needed 3 or more"
answered() { [ "$(k get pod load -o jsonpath='{.status.phase}')" = Succeeded ]; }
within 30 answered || fail "requests were lost: $(k logs load)"

say "$(k logs load)"
say "What the scaler saw:"
k logs -n keda deploy/token-backlog-scaler | grep "default/vllm:" | cut -d' ' -f2,4-
say "PASSED: from 1 to $most replicas and back to 1"
