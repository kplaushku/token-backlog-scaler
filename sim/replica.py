"""Model of one vLLM replica, see docs/model.md."""

import heapq
import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ReplicaModel:
    prompt_tokens_per_second: float = 5_000
    decode_step_seconds: float = 0.040
    decode_seconds_per_extra_sequence: float = 0.040 / 63
    max_running: int = 256
    max_step_tokens: int = 2_048
    kv_tokens: int = 1_300_000

    def step_seconds(self, decoding: int, prompt_tokens: int) -> float:
        decode = self.decode_step_seconds + self.decode_seconds_per_extra_sequence * (decoding - 1) if decoding else 0.0
        return decode + prompt_tokens / self.prompt_tokens_per_second


@dataclass(eq=False, slots=True)
class Request:
    arrived: float
    prompt: int
    output: int
    generated: int = 0
    unread: int = 0
    started: float | None = None
    first_token: float | None = None
    finished: float | None = None


class Replica:
    def __init__(self, model: ReplicaModel, now: float) -> None:
        self.model = model
        self.clock = now
        self.waiting: deque[Request] = deque()
        self.prefilling: list[Request] = []
        self.decoding: list[tuple[int, int, Request]] = []  # heap of (last step, order of admission, request)
        self.steps = 0
        self.admitted = 0
        self.kv_used = 0
        self.busy_seconds = 0.0
        self.prompt_tokens = 0
        self.first_tokens = 0
        self.generation_tokens = 0
        self.finished = 0

    @property
    def running(self) -> int:
        return len(self.prefilling) + len(self.decoding)

    @property
    def idle(self) -> bool:
        return not self.waiting and not self.running

    def submit(self, request: Request, now: float) -> None:
        if self.idle:
            self.clock = max(self.clock, now)
        self.waiting.append(request)

    def advance(self, until: float) -> None:
        while self.clock < until and not self.idle:
            self._preempt_if_full()
            decoding = len(self.decoding)
            prompt_tokens, read = self._schedule_prompts(self.model.max_step_tokens - decoding)
            seconds = self.model.step_seconds(decoding, prompt_tokens)
            steps = 1 if prompt_tokens else self._steps_without_change(until, seconds)
            self.clock += steps * seconds
            self.busy_seconds += steps * seconds
            self.steps += steps
            self.kv_used += steps * decoding
            self.generation_tokens += steps * decoding
            while self.decoding and self.decoding[0][0] <= self.steps:
                self._finish(heapq.heappop(self.decoding)[2])
            for request in read:
                self._emit_first_token(request)

    def _schedule_prompts(self, budget: int) -> tuple[int, list[Request]]:
        available = budget
        read = []
        while budget > 0:
            request = next((r for r in self.prefilling if r.unread), None) or self._admit()
            if request is None:
                break
            chunk = min(request.unread, budget)
            request.unread -= chunk
            budget -= chunk
            if not request.unread:
                read.append(request)
        self.prefilling = [request for request in self.prefilling if request.unread]
        return available - budget, read

    def _admit(self) -> Request | None:
        running = len(self.decoding) + len(self.prefilling)
        if not self.waiting or running >= self.model.max_running:
            return None
        request = self.waiting[0]
        needed = request.prompt + request.generated
        if running and self.kv_used + len(self.decoding) + needed > self.model.kv_tokens:
            return None
        self.waiting.popleft()
        self.prefilling.append(request)
        self.kv_used += needed
        request.unread = needed
        if request.started is None:
            request.started = self.clock
        return request

    def _steps_without_change(self, until: float, seconds: float) -> int:
        """steps are identical until a request finishes or the cache fills up"""
        to_finish = self.decoding[0][0] - self.steps
        to_checkpoint = math.ceil((until - self.clock) / seconds) if until < math.inf else to_finish
        to_full = (self.model.kv_tokens - self.kv_used) // len(self.decoding)
        return max(1, min(to_finish, to_checkpoint, to_full))

    def _emit_first_token(self, request: Request) -> None:
        if request.first_token is None:
            request.first_token = self.clock
            self.first_tokens += 1
            self.prompt_tokens += request.prompt
        request.generated += 1
        self.generation_tokens += 1
        self.kv_used += 1
        if request.generated >= request.output:
            self._finish(request)
        else:
            self.admitted += 1
            heapq.heappush(self.decoding, (self.steps + request.output - request.generated, self.admitted, request))

    def _finish(self, request: Request) -> None:
        request.finished = self.clock
        request.generated = request.output
        self.finished += 1
        self.kv_used -= request.prompt + request.output

    def _preempt_if_full(self) -> None:
        """no room in the KV cache, the newest request is preempted"""
        while self.decoding and self.kv_used + len(self.decoding) > self.model.kv_tokens:
            newest = max(self.decoding, key=lambda entry: entry[1])
            self.decoding.remove(newest)
            heapq.heapify(self.decoding)
            last_step, _, request = newest
            request.generated = request.output - (last_step - self.steps)
            self.kv_used -= request.prompt + request.generated
            self.waiting.appendleft(request)
