from pathlib import Path

import pytest

from sim.hpa import Autoscaler

RECORDED = Path(__file__).parent / "data/hpa-v1.34.2.txt"


def test_answers_match_those_recorded_from_kubernetes() -> None:
    autoscaler = Autoscaler()
    compared = 0
    for number, line in enumerate(RECORDED.read_text().splitlines(), start=1):
        if line.startswith("#"):
            continue
        if line.startswith("autoscaler"):
            limits = dict(word.split("=") for word in line.split()[1:])
            autoscaler = Autoscaler(
                max_replicas=int(limits["max_replicas"]), scale_down_window=float(limits["scale_down_window"])
            )
            continue
        question, answer = line.split(": ")
        now, replicas, metric, target = question.split()
        assert autoscaler.desired(float(now), int(replicas), float(metric), float(target)) == int(answer), number
        compared += 1
    assert compared == 1530


@pytest.mark.parametrize(
    ("replicas", "metric", "target", "expected"),
    [
        (2, 2.1, 0.7, 3),
        (2, 2.101, 0.7, 4),
        (2, 2.1004, 0.7, 3),
        (3, 2.31, 0.7, 3),
        (3, 2.32, 0.7, 4),
        (9, 10, 1, 10),
        (10, 11, 1, 10),
        (10, 12, 1, 12),
    ],
)
def test_metric_to_replicas(replicas: int, metric: float, target: float, expected: int) -> None:
    assert Autoscaler().desired(0.0, replicas, metric, target) == expected


def test_scaling_down_waits_for_the_highest_recommendation_to_expire() -> None:
    autoscaler = Autoscaler(scale_down_window=300)
    assert autoscaler.desired(0, 2, 6, 1) == 6
    assert autoscaler.desired(15, 6, 3, 1) == 6
    assert autoscaler.desired(299, 6, 1, 1) == 6
    assert autoscaler.desired(300, 6, 1, 1) == 3
    assert autoscaler.desired(315, 3, 1, 1) == 1


def test_a_new_autoscaler_does_not_scale_down_at_once() -> None:
    autoscaler = Autoscaler()
    assert autoscaler.desired(0, 5, 0, 1) == 5
    assert autoscaler.desired(300, 5, 0, 1) == 1


def test_scaling_up_adds_four_or_doubles() -> None:
    autoscaler = Autoscaler(max_replicas=30)
    assert autoscaler.desired(0, 1, 100, 1) == 5
    assert autoscaler.desired(5, 5, 100, 1) == 5
    assert autoscaler.desired(15, 5, 100, 1) == 10
    assert autoscaler.desired(30, 10, 100, 1) == 20
    assert autoscaler.desired(45, 20, 100, 1) == 30
