from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path

import pytest

from sim.policies import (
    BestThroughput,
    CalibratedWorkRate,
    InFlight,
    RateAndBacklog,
    TokenBacklog,
    Utilisation,
    Waiting,
)
from sim.replay import Arrival, Scenario, load_trace, replay, scaled
from sim.replica import Replica, ReplicaModel, Request

DATA = Path(__file__).parents[1] / "data"


class Scripted:
    target = 1.0

    def __init__(self, wanted: list[int]) -> None:
        self.wanted = wanted
        self.ready: list[int] = []

    def metric(self, now: float, replicas: Mapping[str, Replica]) -> float:
        self.ready.append(len(replicas))
        return self.wanted[min(len(self.ready), len(self.wanted)) - 1]


def steady(seconds: int) -> list[Arrival]:
    return [Arrival(float(second), prompt=100, output=2) for second in range(seconds + 1)]


def test_a_fixed_deployment_is_paid_for_from_the_first_to_the_last_request() -> None:
    outcome = replay(steady(3600), 3, Scenario())
    assert outcome.replica_hours == pytest.approx(3.0)
    assert outcome.in_time == 1.0


def test_a_new_replica_is_paid_for_at_once_and_serves_after_the_cold_start() -> None:
    policy = Scripted([2])
    outcome = replay(steady(600), policy, Scenario(start_replicas=1, cold_start=60.0))
    assert policy.ready[:6] == [1, 1, 1, 1, 2, 2]
    assert outcome.replica_hours == pytest.approx((600 + 585) / 3600)


def test_a_removed_replica_finishes_its_requests_and_is_paid_for_until_then() -> None:
    long = [Arrival(0.0, 100, 2), Arrival(1.0, 100, 5_001), Arrival(400.0, 100, 2)]
    outcome = replay(long, Scripted([1]), Scenario(start_replicas=2, scale_down_window=0.0))
    assert outcome.replica_hours == pytest.approx((400 + 1.02 + 200) / 3600)


def test_too_few_replicas_make_requests_late() -> None:
    burst = [Arrival(0.0, 5_000, 1) for _ in range(20)]
    assert replay(burst, 1, Scenario()).in_time == 11 / 20
    assert replay(burst, 2, Scenario()).in_time == 1.0


def test_least_busy_routing_avoids_the_loaded_replica() -> None:
    arrivals = [Arrival(0.0, 100_000, 1), Arrival(1.0, 10, 1), Arrival(2.0, 10, 1), Arrival(3.0, 10, 1)]
    assert replay(arrivals, 2, Scenario()).in_time == 3 / 4
    assert replay(arrivals, 2, Scenario(least_busy_routing=True)).in_time == 1.0


def test_what_the_baselines_measure() -> None:
    model = ReplicaModel(max_running=1)
    busy, idle = Replica(model, 0.0), Replica(model, 0.0)
    for _ in range(3):
        busy.submit(Request(0.0, 5_000, 126), 0.0)
    replicas = {"busy": busy, "idle": idle}
    busy.advance(3.0)
    assert Waiting(5).metric(3.0, replicas) == 2
    assert InFlight(5).metric(3.0, replicas) == 3
    busy.advance(15.0)
    assert Utilisation(80).metric(15.0, replicas) == pytest.approx(100, abs=2)


def test_the_scaler_and_the_two_rules_it_was_chosen_over() -> None:
    metrics = {}
    for policy in (TokenBacklog(10, 1), BestThroughput(10, 1), RateAndBacklog(10, 1)):
        replica = Replica(ReplicaModel(), 0.0)
        for _ in range(60):
            replica.waiting.append(Request(0.0, 1_000, 1))
        for now, prompts in ((0, 0), (15, 15), (30, 60)):
            replica.prompt_tokens, replica.first_tokens = prompts * 1_000, prompts
            metrics[type(policy)] = policy.metric(now, {"only": replica})
    assert metrics[TokenBacklog] == pytest.approx(120_000 / 40 / 2_000)
    assert metrics[BestThroughput] == pytest.approx(120_000 / 40 / 3_000)
    assert metrics[RateAndBacklog] == pytest.approx((120_000 / 30 + 60_000 / 10) / 3_000)


def test_longer_prompts_keep_the_tokens_and_not_the_requests() -> None:
    arrivals = [Arrival(0.0, 10, 1), Arrival(1.0, 20, 2), Arrival(2.0, 30, 3)]
    assert scaled(arrivals, 1) == arrivals
    assert scaled(arrivals, 2) == [Arrival(0.0, 20, 1), Arrival(2.0, 60, 3)]


def test_the_load_tested_work_rate_is_one_replica_at_its_limit() -> None:
    arrivals = [Arrival(second / 2, 2_500, 1) for second in range(600)]
    policy = CalibratedWorkRate(1.0, arrivals, ReplicaModel())
    replica = Replica(ReplicaModel(), 0.0)
    for arrival in arrivals[:240]:
        replica.advance(arrival.at)
        replica.submit(Request(arrival.at, arrival.prompt, arrival.output), arrival.at)
    for now in (90.0, 105.0, 120.0):
        load = policy.metric(now, {"only": replica}) / policy.target
    assert load == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize(
    ("name", "requests", "prompt_tokens"), [("code", 8_819, 18_059_974), ("conv", 19_366, 22_361_870)]
)
def test_traces_are_complete(name: str, requests: int, prompt_tokens: int) -> None:
    trace = load_trace(DATA / f"AzureLLMInferenceTrace_{name}.csv")
    assert (len(trace), sum(arrival.prompt for arrival in trace)) == (requests, prompt_tokens)
    assert all(before.at <= after.at for before, after in pairwise(trace))
