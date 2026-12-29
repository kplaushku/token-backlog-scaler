"""Computes the load of a vLLM deployment. No clock and no I/O, the replay uses it too."""

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

# seconds of history
WINDOW = 300.0
# shorter bursts end before a new replica is ready
SHORTEST_BURST = 30.0
# vLLM reports requests as waiting between two engine steps
SHORTEST_QUEUE = 1.0
OBSERVATIONS = 20


@dataclass(frozen=True)
class PodSample:
    waiting: float  # requests
    prompt_tokens: float  # computed since start, without cached tokens
    first_tokens: float  # requests since start


@dataclass(frozen=True)
class Decision:
    load: float  # in replicas at full speed
    needed: float  # prompt tokens/s
    throughput: float | None  # prompt tokens/s per replica
    waiting: float
    silent: int


@dataclass(frozen=True)
class Reading:
    at: float
    processed: float
    started: float
    arrived: float


class Planner:
    def __init__(self, target_wait: float, target_load: float) -> None:
        self.target_wait = target_wait
        self.target_load = target_load
        self._pods: dict[str, tuple[float, PodSample]] = {}
        self._processed = 0.0
        self._started = 0.0
        self._history: deque[Reading] = deque()
        self._with_queue: deque[tuple[float, float]] = deque(maxlen=OBSERVATIONS)  # seconds, tokens
        self._without_queue: deque[tuple[float, float]] = deque()  # time, tokens/s
        self._load = 0.0

    def observe(self, now: float, pods: Mapping[str, PodSample | None]) -> Decision:
        """None stands for a pod that did not answer."""
        progress = []
        for name, sample in pods.items():
            if sample is None:
                continue
            if name in self._pods:
                then, before = self._pods[name]
                tokens = _increase(before.prompt_tokens, sample.prompt_tokens)
                self._processed += tokens
                self._started += _increase(before.first_tokens, sample.first_tokens)
                progress.append((now - then, tokens, min(before.waiting, sample.waiting)))
            self._pods[name] = (now, sample)
        # a silent pod keeps its last reading
        self._pods = {name: last for name, last in self._pods.items() if name in pods}

        waiting = sum(sample.waiting for _, sample in self._pods.values())
        prompt = self._mean_prompt()
        self._observe_throughput(now, progress, prompt)
        reading = Reading(now, self._processed, self._started, self._processed + waiting * prompt)
        needed = self._needed_rate(reading)
        throughput = self._throughput()

        as_it_is = self.target_load * len(pods)
        if not self._history or (waiting and not prompt):
            load = as_it_is  # not enough data yet
        elif throughput:
            load = needed / throughput
        else:
            load = min(as_it_is, self.target_load * self._replicas_by_best_rate(needed))

        silent = sum(sample is None for sample in pods.values())
        if silent:
            load = max(load, self._load if self._history else as_it_is)
        else:
            # an incomplete reading would look like a burst later
            self._history.append(reading)
        self._load = load
        return Decision(load, needed, throughput, waiting, silent)

    def _mean_prompt(self) -> float:
        tokens, requests = self._processed, self._started
        if self._history:
            tokens -= self._history[0].processed
            requests -= self._history[0].started
        if not requests:
            tokens = sum(sample.prompt_tokens for _, sample in self._pods.values())
            requests = sum(sample.first_tokens for _, sample in self._pods.values())
        return tokens / requests if requests else 0.0

    def _observe_throughput(self, now: float, progress: list[tuple[float, float, float]], prompt: float) -> None:
        for seconds, tokens, waiting in progress:
            if waiting and waiting * prompt >= SHORTEST_QUEUE * tokens / seconds:
                self._with_queue.append((seconds, tokens))
            elif tokens:
                self._without_queue.append((now, tokens / seconds))
        while self._without_queue and self._without_queue[0][0] <= now - WINDOW:
            self._without_queue.popleft()

    def _throughput(self) -> float | None:
        tokens = sum(tokens for _, tokens in self._with_queue)
        return tokens / sum(seconds for seconds, _ in self._with_queue) if tokens else None

    def _replicas_by_best_rate(self, needed: float) -> float:
        """Lower bound while no queue has been seen, can only reduce the load."""
        if not needed:
            return 0.0
        best = max((rate for _, rate in self._without_queue), default=0.0)
        return needed / best if best else math.inf

    def _needed_rate(self, now: Reading) -> float:
        """Lowest steady rate that keeps every recent wait under the target, see docs/decisions/0001."""
        while len(self._history) > 1 and self._history[1].at <= now.at - WINDOW:
            self._history.popleft()
        if not self._history:
            return 0.0
        bursts = [(reading.at, now.arrived - reading.arrived) for reading in self._history]
        # the queue at the start of the window counts as arrived then
        bursts.append((self._history[0].at, now.arrived - self._history[0].processed))
        return max(0.0, *(tokens / (max(now.at - at, SHORTEST_BURST) + self.target_wait) for at, tokens in bursts))


def _increase(before: float, after: float) -> float:
    """Counter increase, also after a restart."""
    return after - before if after >= before else after
