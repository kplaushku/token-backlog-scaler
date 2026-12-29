import math
from bisect import bisect_right
from collections import deque
from collections.abc import Mapping, Sequence

from sim.replay import SYNC_SECONDS, Arrival
from sim.replica import Replica, ReplicaModel, Request
from token_backlog_scaler.planner import Planner, PodSample, Reading


class TokenBacklog:
    planner_class = Planner

    def __init__(self, target_wait: float, target_load: float) -> None:
        self.target = target_load
        self.planner = self.planner_class(target_wait, target_load)

    def metric(self, now: float, replicas: Mapping[str, Replica]) -> float:
        samples = {
            name: PodSample(len(replica.waiting), replica.prompt_tokens, replica.first_tokens)
            for name, replica in replicas.items()
        }
        return self.planner.observe(now, samples).load


class _BestThroughput(Planner):
    def _throughput(self) -> float | None:
        return max((tokens / seconds for seconds, tokens in self._with_queue), default=None)


class _RateAndBacklog(_BestThroughput):
    def _needed_rate(self, now: Reading) -> float:
        if not self._history:
            return 0.0
        minute_ago = next((r for r in reversed(self._history) if r.at <= now.at - 60), self._history[0])
        rate = (now.arrived - minute_ago.arrived) / (now.at - minute_ago.at)
        return max(0.0, rate) + (now.arrived - now.processed) / self.target_wait


class BestThroughput(TokenBacklog):
    """Variant: best instead of average throughput."""

    planner_class = _BestThroughput


class RateAndBacklog(TokenBacklog):
    """First version: (arrival rate + backlog / target wait) / best throughput."""

    planner_class = _RateAndBacklog


class Utilisation:
    """sum(DCGM_FI_DEV_GPU_UTIL)"""

    def __init__(self, percent: float) -> None:
        self.target = percent
        self._busy: dict[str, float] = {}

    def metric(self, now: float, replicas: Mapping[str, Replica]) -> float:
        before, self._busy = self._busy, {name: replica.busy_seconds for name, replica in replicas.items()}
        shares = (min(1.0, (busy - before.get(name, 0.0)) / SYNC_SECONDS) for name, busy in self._busy.items())
        return 100 * sum(shares)


class Waiting:
    """sum(vllm:num_requests_waiting)"""

    def __init__(self, requests: float) -> None:
        self.target = requests

    def metric(self, now: float, replicas: Mapping[str, Replica]) -> float:
        return sum(len(replica.waiting) for replica in replicas.values())


class InFlight:
    """sum(vllm:num_requests_running + vllm:num_requests_waiting)"""

    def __init__(self, requests: float) -> None:
        self.target = requests

    def metric(self, now: float, replicas: Mapping[str, Replica]) -> float:
        return sum(len(replica.waiting) + replica.running for replica in replicas.values())


class CalibratedWorkRate:
    """The npd-fcoff trigger of llm-d-autoscaling, calibrated with a load test."""

    WINDOW = 60.0

    def __init__(self, share: float, arrivals: Sequence[Arrival], model: ReplicaModel) -> None:
        self.token_weight = model.step_seconds(64, 0) / 64 * model.prompt_tokens_per_second
        self.target = share * self._load_test(arrivals, model)
        self._arrived = [arrival.at for arrival in arrivals]
        self._before: dict[str, tuple[float, int]] = {}
        self._increases: deque[tuple[float, float, int]] = deque()

    def _load_test(self, arrivals: Sequence[Arrival], model: ReplicaModel) -> float:
        replica = Replica(model, 0.0)
        for arrival in arrivals:
            replica.submit(Request(0.0, arrival.prompt, arrival.output), 0.0)
        replica.advance(math.inf)
        return self._work(replica) / replica.clock

    def _work(self, replica: Replica) -> float:
        return replica.prompt_tokens + self.token_weight * replica.generation_tokens

    def metric(self, now: float, replicas: Mapping[str, Replica]) -> float:
        for name, replica in replicas.items():
            work, finished = self._work(replica), replica.finished
            work_before, finished_before = self._before.get(name, (0.0, 0))
            self._before[name] = (work, finished)
            self._increases.append((now, work - work_before, finished - finished_before))
        while self._increases and self._increases[0][0] <= now - self.WINDOW:
            self._increases.popleft()
        per_request = sum(work for _, work, _ in self._increases) / max(1, sum(done for *_, done in self._increases))
        recent = bisect_right(self._arrived, now) - bisect_right(self._arrived, now - self.WINDOW)
        return recent / self.WINDOW * per_request
