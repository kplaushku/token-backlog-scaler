"""Usage: python -m sim.compare [--sensitivity]"""

import argparse
import functools
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from sim.policies import (
    BestThroughput,
    CalibratedWorkRate,
    InFlight,
    RateAndBacklog,
    TokenBacklog,
    Utilisation,
    Waiting,
)
from sim.replay import Arrival, Outcome, Policy, Scenario, load_trace, replay, scaled
from sim.replica import ReplicaModel

DATA = Path(__file__).parents[1] / "data"
TRACES = ("code", "conv")
# the result depends on when the HPA first looks
FIRST_SYNCS = (3.0, 6.0, 9.0, 12.0, 15.0)


@dataclass(frozen=True)
class Candidate:
    name: str
    setting: str
    settings: Sequence[float]
    build: Callable[[float, Sequence[Arrival], Scenario], Policy | int]


SCALER = Candidate(
    "this scaler", "target load {}", (0.7,), lambda n, _, scenario: TokenBacklog(scenario.target_wait, n)
)
OTHERS = (
    Candidate("fixed size", "{} replicas", range(1, 21), lambda n, *_: int(n)),
    Candidate("GPU utilisation", "{}%", range(30, 100, 10), lambda n, *_: Utilisation(n)),
    Candidate("requests waiting", "{} per replica", (0.25, 0.5, 1, 2, 5, 10, 25), lambda n, *_: Waiting(n)),
    Candidate(
        "requests in flight", "{} per replica", (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96), lambda n, *_: InFlight(n)
    ),
    Candidate(
        "work rate, load tested",
        "{} of capacity",
        (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1),
        lambda n, arrivals, scenario: CalibratedWorkRate(n, arrivals, scenario.replica),
    ),
)
VARIANTS = (
    replace(SCALER, settings=(0.4, 0.5, 0.6, 0.8, 0.9)),
    Candidate(
        "best throughput",
        "target load {}",
        (0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        lambda n, _, scenario: BestThroughput(scenario.target_wait, n),
    ),
    Candidate(
        "rate + backlog / wait",
        "target load {}",
        (0.5, 0.6, 0.7, 0.8, 0.9, 1),
        lambda n, _, scenario: RateAndBacklog(scenario.target_wait, n),
    ),
)
CANDIDATES = (SCALER, *OTHERS, *VARIANTS)

BASE = Scenario()
SMALL_CACHE = replace(BASE.replica, kv_tokens=60_000)
SENSITIVITY = {
    "base": BASE,
    "start within 5 s": replace(BASE, target_wait=5.0),
    "start within 30 s": replace(BASE, target_wait=30.0),
    "cold start 30 s": replace(BASE, cold_start=30.0),
    "cold start 60 s": replace(BASE, cold_start=60.0),
    "cold start 420 s": replace(BASE, cold_start=420.0),
    "replicas twice as fast": replace(BASE, replica=ReplicaModel(10_000, 0.020, 0.020 / 63)),
    "replicas half as fast": replace(BASE, replica=ReplicaModel(2_500, 0.080, 0.080 / 63)),
    "KV cache of 60,000 tokens": replace(BASE, replica=SMALL_CACHE),
    "least busy replica first": replace(BASE, least_busy_routing=True),
    "at most 10 replicas": replace(BASE, max_replicas=10),
    "scale-down window 900 s": replace(BASE, scale_down_window=900.0),
    "prompts ten times as long": replace(BASE, prompt_scale=10),
}

Outcomes = dict[tuple[str, float], Outcome]


@functools.cache
def traffic(name: str, prompt_scale: int) -> list[Arrival]:
    return scaled(load_trace(DATA / f"AzureLLMInferenceTrace_{name}.csv"), prompt_scale)


def run(job: tuple[str, int, float, Scenario]) -> Outcome:
    # lambdas cannot be pickled
    name, candidate, setting, scenario = job
    arrivals = traffic(name, scenario.prompt_scale)
    return replay(arrivals, CANDIDATES[candidate].build(setting, arrivals, scenario), scenario)


def measure(pool: ProcessPoolExecutor, name: str, scenario: Scenario, candidates: Sequence[Candidate]) -> Outcomes:
    keys = [(CANDIDATES.index(candidate), setting) for candidate in candidates for setting in candidate.settings]
    jobs = [(name, *key, replace(scenario, first_sync=first)) for key in keys for first in FIRST_SYNCS]
    outcomes = pool.map(run, jobs, chunksize=4)
    averages = {}
    for index, setting in keys:
        group = [next(outcomes) for _ in FIRST_SYNCS]
        averages[CANDIDATES[index].name, setting] = Outcome(
            sum(outcome.in_time for outcome in group) / len(group),
            sum(outcome.replica_hours for outcome in group) / len(group),
        )
    return averages


def cheapest_match(outcomes: Outcomes, candidate: Candidate, in_time: float) -> float | None:
    enough = [setting for setting in candidate.settings if outcomes[candidate.name, setting].in_time >= in_time]
    return min(enough, key=lambda setting: outcomes[candidate.name, setting].replica_hours, default=None)


def row(candidate: Candidate, setting: float, outcome: Outcome) -> str:
    text = candidate.setting.format(setting)
    return f"  {candidate.name:23} {text:18} {outcome.in_time:7.1%} {outcome.replica_hours:14.2f}"


def result(name: str, arrivals: Sequence[Arrival], outcomes: Outcomes) -> None:
    prompt, output = (sum(getattr(a, field) for a in arrivals) / len(arrivals) for field in ("prompt", "output"))
    print(f"\n{name}: {len(arrivals):,} requests of {prompt:,.0f} prompt and {output:,.0f} generated tokens on average")
    print(f"  {'policy':23} {'setting':18} {'in time':>7} {'replica hours':>14}")
    scaler = outcomes[SCALER.name, SCALER.settings[0]]
    print(row(SCALER, SCALER.settings[0], scaler))
    for candidate in OTHERS:
        setting = cheapest_match(outcomes, candidate, scaler.in_time)
        if setting is None:
            best = max(candidate.settings, key=lambda setting: outcomes[candidate.name, setting].in_time)
            print(row(candidate, best, outcomes[candidate.name, best]), "  never as many in time")
        else:
            outcome = outcomes[candidate.name, setting]
            print(row(candidate, setting, outcome), f"{outcome.replica_hours / scaler.replica_hours - 1:+7.0%}")


def compare(pool: ProcessPoolExecutor, scenario: Scenario) -> None:
    print(f"In time: starts within {scenario.target_wait:.0f} s. A new replica takes {scenario.cold_start:.0f} s.")
    print(f"Averages of {len(FIRST_SYNCS)} replays with the first look of the HPA at different moments.")
    print("For every other policy, the cheapest setting that gets as many requests in time as this scaler does,")
    print("picked after seeing the results.")
    measured = {name: measure(pool, name, scenario, CANDIDATES) for name in TRACES}
    for name, outcomes in measured.items():
        result(name, traffic(name, scenario.prompt_scale), outcomes)
    print("\nEvery setting tried")
    for name, outcomes in measured.items():
        print(f"\n{name}")
        for candidate in CANDIDATES:
            for setting in candidate.settings:
                print(row(candidate, setting, outcomes[candidate.name, setting]))


def sensitivity(pool: ProcessPoolExecutor) -> None:
    print("What the other policies cost, compared with this scaler, to get as many requests in time.")
    print("Settings are picked for each line after seeing the results. A dash means that no setting gets there.\n")
    headers = ("fixed", "GPU", "waiting", "in flight", "load tested")
    print(f"{'':25} {'':4} {'this scaler':>14}" + "".join(f"{header:>12}" for header in headers))
    for title, scenario in SENSITIVITY.items():
        for name in TRACES:
            outcomes = measure(pool, name, scenario, (SCALER, *OTHERS))
            scaler = outcomes[SCALER.name, SCALER.settings[0]]
            line = f"{title:25} {name} {scaler.in_time:6.1%} {scaler.replica_hours:5.2f} h"
            for other in OTHERS:
                setting = cheapest_match(outcomes, other, scaler.in_time)
                hours = None if setting is None else outcomes[other.name, setting].replica_hours
                line += f"{'-' if hours is None else f'{hours / scaler.replica_hours - 1:+.0%}':>12}"
            print(line, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--sensitivity", action="store_true", help="every scenario, one line each")
    choice.add_argument("--scenario", choices=SENSITIVITY, default="base", metavar="NAME", help="one scenario in full")
    arguments = parser.parse_args()
    with ProcessPoolExecutor() as pool:
        if arguments.sensitivity:
            sensitivity(pool)
        else:
            compare(pool, SENSITIVITY[arguments.scenario])


if __name__ == "__main__":
    main()
