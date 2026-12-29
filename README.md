# token-backlog-scaler

[![ci](https://github.com/kplaushku/token-backlog-scaler/actions/workflows/ci.yml/badge.svg)](https://github.com/kplaushku/token-backlog-scaler/actions/workflows/ci.yml)

[KEDA](https://keda.sh) external scaler for [vLLM](https://github.com/vllm-project/vllm). It scales on the prompt tokens
that have to be processed and on the measured throughput of a replica, so that requests start within a target time. No
threshold and no load test are needed.

## Quick start

Requires Docker. The script starts a k3s cluster with KEDA and a stand-in for vLLM, generates load for 30 seconds and
removes the cluster. It takes about 5 minutes.

```sh
git clone https://github.com/kplaushku/token-backlog-scaler
cd token-backlog-scaler
e2e/k3s.sh
```

Log of the scaler during the test (240 requests of 1,000 tokens, 2,000 tokens per second and replica):

```
10:42:27,573 default/vllm: pods=1 silent=0 waiting=0 needed=0 throughput=unknown load=0.70 replicas=1
10:42:42,479 default/vllm: pods=1 silent=0 waiting=74 needed=2475 throughput=unknown load=0.70 replicas=1
10:42:57,304 default/vllm: pods=1 silent=0 waiting=166 needed=5467 throughput=1863 load=2.94 replicas=5
10:43:12,242 default/vllm: pods=5 silent=0 waiting=157 needed=4355 throughput=1928 load=2.26 replicas=4
10:43:27,043 default/vllm: pods=5 silent=0 waiting=129 needed=3422 throughput=1907 load=1.79 replicas=3
10:43:56,792 default/vllm: pods=3 silent=0 waiting=71 needed=2395 throughput=1915 load=1.25 replicas=2
10:45:26,074 default/vllm: pods=2 silent=0 waiting=0 needed=1261 throughput=1900 load=0.66 replicas=1
```

## Installation

Requires KEDA 2.17 or later and vLLM 0.16 or later.

```sh
kubectl apply -f deploy/scaler.yaml -f deploy/example.yaml
kubectl logs -n keda deployment/token-backlog-scaler --follow
```

[deploy/example.yaml](deploy/example.yaml) contains a headless Service for the vLLM pods and a ScaledObject with this
trigger:

```yaml
triggers:
  - type: external
    metadata:
      scalerAddress: token-backlog-scaler.keda:6000
      service: vllm-pods
      port: "8000"
      targetWaitSeconds: "10"
      targetLoad: "0.7"
```

| Setting | Default | Description |
| --- | --- | --- |
| `service` | required | Headless Service of the vLLM pods, in the namespace of the ScaledObject |
| `port` | 8000 | Port of vLLM |
| `targetWaitSeconds` | 10 | Maximum time before a request starts |
| `targetLoad` | 0.7 | Target load per replica, 1 is full speed |

By default vLLM aborts running requests when a pod is terminated. Set `--shutdown-timeout` in vLLM and
`terminationGracePeriodSeconds` in the pod to a value above the duration of the longest answers.

## How it works

Every 15 seconds the HPA asks KEDA, and KEDA asks the scaler, which reads `/metrics` from every ready pod.

- Demand: the lowest steady rate that would have kept the wait of every request in the last five minutes below the
  target, in prompt tokens per second.
- Throughput: the average of the last 20 observations of a replica with a queue. Tokens from the prefix cache are
  excluded.
- Load: demand divided by throughput. This is the metric for the HPA.

A pod that does not answer keeps its last values, and the scaler does not scale down until it answers. If no pod answers,
the HPA keeps the current number of replicas.

The design decisions are in [docs/decisions](docs/decisions).

## Benchmark

`uv run python -m sim.compare` replays two traces from Azure against a model of the replicas (Llama-2-70B on eight A100,
see [docs/model.md](docs/model.md)). For the other policies it uses the cheapest setting that serves at least as many
requests in time.

```
code: 8,819 requests of 2,048 prompt and 28 generated tokens on average
  policy                  setting            in time  replica hours
  this scaler             target load 0.7      83.0%           4.97
  fixed size              5 replicas           91.4%           4.77     -4%
  GPU utilisation         70%                  86.8%          10.78   +117%
  requests waiting        0.5 per replica      75.6%          15.37   never as many in time
  requests in flight      8 per replica        88.9%          11.06   +123%
  work rate, load tested  0.6 of capacity      85.6%           5.98    +20%

conv: 19,366 requests of 1,155 prompt and 211 generated tokens on average
  policy                  setting            in time  replica hours
  this scaler             target load 0.7      98.4%           4.18
  fixed size              4 replicas          100.0%           3.89     -7%
  GPU utilisation         90%                 100.0%          12.15   +190%
  requests waiting        0.25 per replica     96.8%          10.60   never as many in time
  requests in flight      32 per replica      100.0%           5.63    +35%
  work rate, load tested  1 of capacity       100.0%           3.27    -22%
```

A fixed size is cheaper if the right number of replicas is known in advance. A work rate from a load test is cheaper on
one of the two traces and is the better choice if a load test exists for every model.

The complete output is in [docs/results.txt](docs/results.txt) and [docs/sensitivity.txt](docs/sensitivity.txt).

## Limitations

- The benchmark is a simulation. The scaler was tested with a stand-in for vLLM and with vLLM on a CPU, not on a GPU.
- It cannot react faster than the start of a new replica.
- Scaling to zero is not supported.
- The measured throughput is kept in memory and lost on a restart.
- Prefill and decode in separate deployments are not supported.
- The gRPC service has no TLS and no authentication. `deploy/scaler.yaml` contains a NetworkPolicy.

## Related projects

- [llm-d](https://github.com/llm-d/llm-d-autoscaling): autoscaling for its own router, with KEDA triggers.
- [vLLM production stack](https://github.com/vllm-project/production-stack/blob/main/tutorials/20-keda-autoscaling.md):
  KEDA with the number of waiting requests from Prometheus.
- [keda-gpu-scaler](https://github.com/pmady/keda-gpu-scaler): scaling on GPU metrics.

## License

MIT, see [LICENSE](LICENSE). `proto/externalscaler.proto` is from KEDA (Apache License 2.0). The traces in `data/` are
from Microsoft (CC BY 4.0), see [data/README.md](data/README.md).
