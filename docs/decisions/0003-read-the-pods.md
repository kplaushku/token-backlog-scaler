# 3. Read metrics from the pods

## Context

Most people scale vLLM with KEDA's Prometheus trigger and one query. This rule does not fit in one: the throughput of a
replica counts only while that replica has a queue, and has to be remembered long after the queue is gone. So there is a
service, and it could take its numbers from Prometheus or from the pods.

## Decision

It resolves a headless Service, which gives the address of every ready pod, and reads `/metrics` from each of them every
time the HPA asks, about every 15 seconds.

- It knows which pods exist and which of them did not answer. In Prometheus a pod that stops answering goes
  [stale](https://prometheus.io/docs/prometheus/latest/querying/basics/#staleness) and drops out of the sum, and a sum
  with a pod missing looks like less work.
- There is no scrape interval between what happens and what it sees, and Prometheus is not needed.
- It takes no permissions: DNS lists the pods, so the scaler never talks to the Kubernetes API.

While a pod is silent, the scaler keeps counting the requests that were waiting there and never asks for less than
before. If no pod answers it returns an error, and the HPA leaves the replicas alone.

## Consequences

- What it has seen is in memory. Two copies would see half of the readings each, so there is one, and a restart forgets
  how fast a replica is. Until it sees a queue again it can keep the replicas that are there or let some go, but not add
  any.
- The scaler must be able to reach the pods, which a network policy may forbid.
- If someone points it at a normal Service, every reading comes from some pod at random and the numbers mean nothing. A
  name that resolves to one address looks the same in both cases, so the scaler cannot tell.

## Alternatives considered

- Prometheus as the source, and recording rules that do the arithmetic in PromQL.
- The Kubernetes API to list the pods. It would also show the pods that are starting, but at the price of a service
  account that can read pods in every namespace.
