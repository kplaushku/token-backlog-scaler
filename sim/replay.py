"""Replays a trace against modelled replicas and a scaling policy."""

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Protocol

from sim.hpa import Autoscaler
from sim.replica import Replica, ReplicaModel, Request

SYNC_SECONDS = 15.0


@dataclass(frozen=True)
class Arrival:
    at: float
    prompt: int
    output: int


@dataclass(frozen=True)
class Scenario:
    replica: ReplicaModel = field(default_factory=ReplicaModel)
    target_wait: float = 10.0
    cold_start: float = 180.0
    start_replicas: int = 2
    max_replicas: int = 20
    scale_down_window: float = 300.0
    least_busy_routing: bool = False
    prompt_scale: int = 1
    first_sync: float = SYNC_SECONDS


class Policy(Protocol):
    target: float

    def metric(self, now: float, replicas: Mapping[str, Replica]) -> float: ...


@dataclass(frozen=True)
class Outcome:
    in_time: float
    replica_hours: float


@dataclass(eq=False)
class Pod:
    name: str
    replica: Replica
    created: float
    ready: float


class Deployment:
    def __init__(self, scenario: Scenario, replicas: int) -> None:
        self.scenario = scenario
        self.created = 0
        self.paid_seconds = 0.0
        self.pods: list[Pod] = []
        self.turn = 0
        for _ in range(replicas):
            self._add(0.0, 0.0)

    def _add(self, now: float, ready: float) -> None:
        self.created += 1
        self.pods.append(Pod(f"pod-{self.created}", Replica(self.scenario.replica, ready), now, ready))

    def _remove_newest(self, now: float) -> None:
        """Stops new requests and finishes the running ones."""
        pod = self.pods.pop()
        pod.replica.advance(math.inf)
        self.paid_seconds += max(now, pod.replica.clock if pod.ready <= now else now) - pod.created

    def ready(self, now: float) -> list[Pod]:
        return [pod for pod in self.pods if pod.ready <= now]

    def route(self, request: Request) -> None:
        now = request.arrived
        ready = self.ready(now)
        if self.scenario.least_busy_routing:
            for pod in ready:
                pod.replica.advance(now)
            pod = min(ready, key=lambda pod: len(pod.replica.waiting) + pod.replica.running)
        else:
            pod = ready[self.turn % len(ready)]
            self.turn += 1
            pod.replica.advance(now)
        pod.replica.submit(request, now)

    def sync(self, now: float, policy: Policy, autoscaler: Autoscaler) -> None:
        ready = self.ready(now)
        for pod in ready:
            pod.replica.advance(now)
        metric = policy.metric(now, {pod.name: pod.replica for pod in ready})
        wanted = autoscaler.desired(now, len(self.pods), metric, policy.target)
        while len(self.pods) < wanted:
            self._add(now, now + self.scenario.cold_start)
        while len(self.pods) > wanted:
            self._remove_newest(now)

    def close(self, now: float) -> None:
        for pod in self.pods:
            self.paid_seconds += now - pod.created
            pod.replica.advance(math.inf)


def replay(arrivals: Sequence[Arrival], policy: Policy | int, scenario: Scenario) -> Outcome:
    """A number instead of a policy means a fixed size."""
    deployment = Deployment(scenario, policy if isinstance(policy, int) else scenario.start_replicas)
    autoscaler = Autoscaler(max_replicas=scenario.max_replicas, scale_down_window=scenario.scale_down_window)
    requests = [Request(arrival.at, arrival.prompt, arrival.output) for arrival in arrivals]
    next_sync = scenario.first_sync
    for request in requests:
        if not isinstance(policy, int):
            while next_sync <= request.arrived:
                deployment.sync(next_sync, policy, autoscaler)
                next_sync += SYNC_SECONDS
        deployment.route(request)
    deployment.close(requests[-1].arrived)
    in_time = sum(r.started is not None and r.started - r.arrived <= scenario.target_wait for r in requests)
    return Outcome(in_time / len(requests), deployment.paid_seconds / 3600)


def scaled(arrivals: Sequence[Arrival], times: int) -> list[Arrival]:
    return [replace(arrival, prompt=arrival.prompt * times) for arrival in arrivals[::times]]


def load_trace(path: Path) -> list[Arrival]:
    with path.open(newline="") as file:
        rows = [
            (datetime.fromisoformat(row["TIMESTAMP"][:26]), int(row["ContextTokens"]), int(row["GeneratedTokens"]))
            for row in csv.DictReader(file)
        ]
    return [Arrival((at - rows[0][0]).total_seconds(), prompt, output) for at, prompt, output in rows]
