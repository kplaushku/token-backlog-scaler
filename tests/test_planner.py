from collections.abc import Iterable

import pytest

from token_backlog_scaler.planner import OBSERVATIONS, WINDOW, Decision, Planner, PodSample

SECONDS = 15


class Fleet:
    def __init__(self, *names: str) -> None:
        self.planner = Planner(target_wait=10, target_load=0.5)
        self.now = 1_000.0
        self.pods: dict[str, PodSample | None] = {name: PodSample(0, 0, 0) for name in names}
        self.decision = self.read()

    def read(self) -> Decision:
        self.decision = self.planner.observe(self.now, self.pods)
        self.now += SECONDS
        return self.decision

    def step(self, name: str = "a", *, done: float = 0, waiting: float = 0, prompt: float = 1_000) -> None:
        before = self.pods[name] or PodSample(0, 0, 0)
        self.pods[name] = PodSample(waiting, before.prompt_tokens + done * prompt, before.first_tokens + done)

    def run(self, steps: Iterable[tuple[float, float]], name: str = "a") -> Decision:
        for done, waiting in steps:
            self.step(name, done=done, waiting=waiting)
            self.read()
        return self.decision


def with_known_throughput() -> Fleet:
    fleet = Fleet("a")
    fleet.run([(15, 60), (15, 45), (15, 30), (15, 15), (15, 0)])
    fleet.run([(0, 0)] * (int(WINDOW) // SECONDS + 1))
    assert (fleet.decision.throughput, fleet.decision.needed) == (1_000, 0)
    return fleet


def test_throughput_is_what_a_pod_does_while_it_has_a_queue() -> None:
    fleet = Fleet("a", "b")
    fleet.step("a", done=30, waiting=40)
    fleet.step("b", done=3)
    fleet.read()
    assert fleet.decision.throughput is None
    fleet.step("a", done=30, waiting=40)
    fleet.step("b", done=3)
    assert fleet.read().throughput == 2_000
    fleet.step("a", done=15, waiting=40)
    fleet.step("b", done=3)
    assert fleet.read().throughput == 1_500


def test_throughput_is_remembered_after_the_queue_is_gone() -> None:
    fleet = with_known_throughput()
    fleet.run([(1, 0)] * 500)
    assert fleet.decision.throughput == 1_000


def test_only_the_latest_observations_count() -> None:
    fleet = with_known_throughput()
    fleet.run([(45, 60)] * (OBSERVATIONS + 1))
    assert fleet.decision.throughput == 3_000


def test_one_request_caught_waiting_is_not_a_queue() -> None:
    fleet = Fleet("a")
    fleet.run([(150, 1)] * 5)
    assert fleet.decision.throughput is None


@pytest.mark.parametrize(
    ("steps", "needed"),
    [
        ([(15, 0)] * 4, 60_000 / (60 + 10)),
        ([(60, 0)], 60_000 / (30 + 10)),
        ([(60, 0), (0, 0), (0, 0), (0, 0)], 60_000 / (60 + 10)),
        ([(15, 45)], 60_000 / (30 + 10)),
        ([(1, 0)] * 10 + [(60, 0)], 61_000 / (30 + 10)),
    ],
)
def test_needed_rate(steps: list[tuple[float, float]], needed: float) -> None:
    fleet = with_known_throughput()
    fleet.run(steps)
    assert fleet.decision.needed == pytest.approx(needed)
    assert fleet.decision.load == pytest.approx(needed / 1_000)


def test_a_queue_older_than_the_window_still_counts() -> None:
    fleet = with_known_throughput()
    fleet.run([(15, 900)] + [(15, 900 - 15 * i) for i in range(1, 41)])
    assert fleet.decision.waiting == 300
    assert fleet.decision.needed == pytest.approx((300_000 + 300_000) / (WINDOW + 10))


def test_the_size_of_a_waiting_prompt_is_that_of_the_recent_ones() -> None:
    fleet = with_known_throughput()
    fleet.step(done=10, waiting=10, prompt=5_000)
    assert fleet.read().needed == pytest.approx(100_000 / (30 + 10))


def test_an_idle_deployment_needs_nothing() -> None:
    assert Fleet("a", "b", "c").run([(0, 0)] * 3).load == 0


def test_the_first_reading_asks_for_what_is_there() -> None:
    fleet = Fleet("a", "b", "c")
    assert fleet.decision.load / 0.5 == 3


def test_the_first_sight_of_a_queue_is_no_reason_to_add_replicas() -> None:
    fleet = Fleet("a", "b")
    fleet.step("a", done=10, waiting=100)
    fleet.step("b", done=10)
    assert fleet.read().throughput is None
    assert fleet.decision.load / 0.5 == 2
    fleet.step("a", done=30, waiting=100)
    fleet.step("b", done=10)
    assert fleet.read().throughput == 2_000
    assert fleet.decision.load / 0.5 > 2


def test_before_a_queue_was_seen_it_gives_back_replicas_that_others_could_replace() -> None:
    fleet = Fleet("a", "b", "c", "d")
    for name in "abcd":
        fleet.step(name, done=60)
    fleet.read()
    for _ in range(int(WINDOW) // SECONDS - 1):
        for name in "abcd":
            fleet.step(name, done=5)
        fleet.read()
    assert fleet.decision.throughput is None
    assert fleet.decision.load / 0.5 < 1


def test_what_a_pod_did_more_than_five_minutes_ago_gives_back_no_replica() -> None:
    fleet = Fleet("a", "b", "c", "d")
    for name in "abcd":
        fleet.step(name, done=60)
    fleet.read()
    for _ in range(int(WINDOW) // SECONDS + 1):
        for name in "abcd":
            fleet.step(name, done=5)
        fleet.read()
    assert fleet.decision.throughput is None
    assert 3 < fleet.decision.load / 0.5 < 4


def test_requests_waiting_for_a_deployment_that_never_answered_any_keep_it_as_it_is() -> None:
    fleet = Fleet("a", "b")
    fleet.step("a", waiting=5)
    assert fleet.read().load / 0.5 == 2


def test_a_silent_pod_is_not_an_idle_pod() -> None:
    fleet = Fleet("a", "b")
    fleet.run([(15, 60)] * 3)
    busy = fleet.decision
    fleet.pods["a"] = None
    for _ in range(100):
        quiet = fleet.read()
        assert quiet.silent == 1
        assert quiet.waiting == 60
        assert quiet.load >= busy.load


def test_the_pods_that_answer_can_still_ask_for_more() -> None:
    fleet = with_known_throughput()
    fleet.pods["b"] = None
    before = fleet.read().load
    fleet.step("a", done=15, waiting=600)
    assert fleet.read().load > before


def test_the_work_of_a_pod_that_was_silent_is_not_a_burst() -> None:
    fleet = with_known_throughput()
    fleet.pods["a"] = None
    for _ in range(4):
        fleet.read()
    fleet.pods["a"] = PodSample(0, 75_000 + 75_000, 75 + 75)
    assert fleet.read().needed == pytest.approx(75_000 / (75 + 10))


def test_a_restarted_pod_counts_from_zero() -> None:
    fleet = with_known_throughput()
    fleet.pods["a"] = PodSample(waiting=0, prompt_tokens=20_000, first_tokens=20)
    assert fleet.read().needed == pytest.approx(20_000 / (30 + 10))


def test_a_new_pod_does_not_bring_its_past_with_it() -> None:
    fleet = with_known_throughput()
    fleet.pods["b"] = PodSample(waiting=0, prompt_tokens=9_000_000, first_tokens=9_000)
    assert fleet.read().needed == 0


def test_the_queue_of_a_removed_pod_goes_with_it() -> None:
    fleet = Fleet("a", "b")
    fleet.step("a", done=15, waiting=30)
    fleet.step("b", done=15, waiting=30)
    assert fleet.read().waiting == 60
    del fleet.pods["b"]
    assert fleet.read().waiting == 30


def test_a_long_prompt_that_takes_several_readings_is_averaged_out() -> None:
    fleet = Fleet("a")
    fleet.step(waiting=2, done=1, prompt=30_000)
    fleet.read()
    fleet.step(waiting=2, done=0)
    fleet.read()
    fleet.step(waiting=2, done=1, prompt=60_000)
    assert fleet.read().throughput == 60_000 / 30
