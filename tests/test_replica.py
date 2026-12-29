from dataclasses import replace

import pytest

from sim.replica import Replica, ReplicaModel, Request

MODEL = ReplicaModel(
    prompt_tokens_per_second=1_000,
    decode_step_seconds=0.1,
    decode_seconds_per_extra_sequence=0.0,
    max_running=2,
    max_step_tokens=500,
    kv_tokens=10_000,
)


def serve(model: ReplicaModel, requests: list[Request], checkpoint: float = 1e6) -> Replica:
    replica = Replica(model, 0.0)
    for request in requests:
        while replica.clock < request.arrived and not replica.idle:
            replica.advance(min(request.arrived, replica.clock + checkpoint))
        replica.submit(request, request.arrived)
    while not replica.idle:
        replica.advance(replica.clock + checkpoint)
    return replica


def test_a_request_takes_its_prompt_and_then_one_step_per_token() -> None:
    request = Request(arrived=3.0, prompt=1_000, output=11)
    serve(MODEL, [request])
    assert (request.started, request.first_token) == (3.0, 4.0)
    assert request.finished == pytest.approx(5.0)


def test_decoding_slows_down_with_the_batch() -> None:
    model = ReplicaModel()
    assert model.step_seconds(1, 0) == pytest.approx(0.040)
    assert model.step_seconds(64, 0) == pytest.approx(0.080)


def test_a_request_waits_for_a_free_sequence_slot() -> None:
    requests = [Request(0.0, 100, 11), Request(0.0, 100, 31), Request(0.0, 100, 1)]
    serve(MODEL, requests)
    assert requests[0].started == requests[1].started == 0.0
    assert requests[2].started == requests[0].finished


def test_a_request_waits_until_its_whole_prompt_fits_in_the_kv_cache() -> None:
    requests = [Request(0.0, 700, 21), Request(0.0, 400, 1)]
    serve(replace(MODEL, kv_tokens=1_000), requests)
    assert requests[1].started == requests[0].finished


def test_the_newest_sequence_is_read_again_when_the_kv_cache_fills_up() -> None:
    requests = [Request(0.0, 400, 200), Request(0.0, 400, 200)]
    replica = serve(replace(MODEL, kv_tokens=1_000), requests)
    alone = [Request(0.0, 400, 200)]
    serve(MODEL, alone)
    assert requests[0].finished is not None
    assert requests[1].finished is not None
    assert alone[0].finished is not None
    assert requests[1].finished > requests[0].finished >= alone[0].finished
    assert (replica.prompt_tokens, replica.first_tokens, replica.finished) == (800, 2, 2)
    assert replica.generation_tokens == 400
    assert replica.kv_used == 0


def test_prompt_tokens_are_counted_when_the_first_token_comes_out() -> None:
    replica = Replica(MODEL, 0.0)
    replica.submit(Request(0.0, 1_000, 50), 0.0)
    replica.advance(0.4)
    assert (replica.running, replica.prompt_tokens, replica.first_tokens) == (1, 0, 0)
    replica.advance(0.9)
    assert (replica.running, replica.prompt_tokens, replica.first_tokens) == (1, 1_000, 1)


@pytest.mark.parametrize("kv_tokens", [900, 10_000])
def test_looking_at_a_replica_does_not_change_what_it_does(kv_tokens: int) -> None:
    def requests() -> list[Request]:
        return [Request(i * 0.37, 50 + 97 * i % 700, 1 + 31 * i % 90) for i in range(40)]

    model = replace(MODEL, max_running=5, kv_tokens=kv_tokens)
    rarely, often = requests(), requests()
    serve(model, rarely)
    serve(model, often, checkpoint=0.03)
    for one, other in zip(rarely, often, strict=True):
        assert one.started == pytest.approx(other.started)
        assert one.finished == pytest.approx(other.finished)
