import functools
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from sim.policies import CalibratedWorkRate, InFlight, Utilisation, Waiting
from sim.replay import Arrival, Outcome, Policy, Scenario, load_trace, replay

DATA = Path(__file__).parents[1] / "data"
TRACES = ("code", "conv")
FIRST_SYNCS = (3.0, 6.0, 9.0, 12.0, 15.0)


@dataclass(frozen=True)
class Candidate:
    name: str
    unit: str
    settings: Sequence[float]
    build: Callable[[float, Sequence[Arrival], Scenario], Policy | int]


CANDIDATES = (
    Candidate("fixed size", "replicas", range(2, 13), lambda n, _arrivals, _scenario: int(n)),
    Candidate("GPU utilisation", "%", range(30, 100, 10), lambda n, _arrivals, _scenario: Utilisation(n)),
    Candidate("waiting requests", "each", (1, 2, 5, 10, 25), lambda n, _arrivals, _scenario: Waiting(n)),
    Candidate(
        "requests in flight", "each", (1, 2, 4, 8, 12, 16, 24, 32, 48, 64), lambda n, _arrivals, _scenario: InFlight(n)
    ),
    Candidate(
        "work rate, load tested",
        "of capacity",
        (0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        lambda n, arrivals, scenario: CalibratedWorkRate(n, arrivals, scenario.replica),
    ),
)

trace = functools.cache(lambda name: load_trace(DATA / f"AzureLLMInferenceTrace_{name}.csv"))


def run(job: tuple[str, int, float, Scenario]) -> Outcome:
    name, candidate, setting, scenario = job
    arrivals = trace(name)
    return replay(arrivals, CANDIDATES[candidate].build(setting, arrivals, scenario), scenario)


def measure(pool: ProcessPoolExecutor, name: str, scenario: Scenario) -> dict[tuple[int, float], Outcome]:
    keys = [(index, setting) for index, candidate in enumerate(CANDIDATES) for setting in candidate.settings]
    jobs = [(name, *key, replace(scenario, first_sync=first)) for key in keys for first in FIRST_SYNCS]
    outcomes = list(pool.map(run, jobs, chunksize=4))
    count = len(FIRST_SYNCS)
    return {
        key: Outcome(
            sum(o.in_time for o in outcomes[i * count : (i + 1) * count]) / count,
            sum(o.replica_hours for o in outcomes[i * count : (i + 1) * count]) / count,
        )
        for i, key in enumerate(keys)
    }


def main() -> None:
    with ProcessPoolExecutor() as pool:
        for name in TRACES:
            print(f"\n{name}: {len(trace(name)):,} requests")
            for (index, setting), outcome in measure(pool, name, Scenario()).items():
                candidate = CANDIDATES[index]
                print(
                    f"  {candidate.name:24} {setting:>5} {candidate.unit:12}"
                    f" {outcome.in_time:6.1%} {outcome.replica_hours:6.2f} h"
                )


if __name__ == "__main__":
    main()
