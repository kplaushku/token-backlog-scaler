from sim.compare import CANDIDATES, SCALER, Candidate, Outcomes, cheapest_match
from sim.replay import Outcome


def test_the_setting_shown_is_the_cheapest_that_does_as_well() -> None:
    policy = Candidate("policy", "{}", (1, 2, 3), lambda n, *_: int(n))
    outcomes: Outcomes = {
        ("policy", 1): Outcome(0.90, 5.0),
        ("policy", 2): Outcome(0.80, 3.0),
        ("policy", 3): Outcome(0.85, 4.0),
    }
    assert cheapest_match(outcomes, policy, in_time=0.80) == 2
    assert cheapest_match(outcomes, policy, in_time=0.81) == 3
    assert cheapest_match(outcomes, policy, in_time=0.90) == 1
    assert cheapest_match(outcomes, policy, in_time=0.91) is None


def test_the_scaler_is_shown_with_its_default_and_not_with_its_best_setting() -> None:
    assert SCALER.settings == (0.7,)
    tried = [(candidate.name, setting) for candidate in CANDIDATES for setting in candidate.settings]
    assert len(tried) == len(set(tried))
