import asyncio
import threading
from collections.abc import Iterator
from types import SimpleNamespace

import grpc
import pytest

from token_backlog_scaler import scaler as service
from token_backlog_scaler.externalscaler_pb2 import GetMetricsRequest, ScaledObjectRef
from token_backlog_scaler.externalscaler_pb2_grpc import ExternalScalerStub, add_ExternalScalerServicer_to_server
from token_backlog_scaler.planner import PodSample
from token_backlog_scaler.scaler import METRIC, Scaler, Settings, read_settings

GOOD = {"scalerAddress": "token-backlog-scaler.keda:6000", "service": "vllm-pods"}


def ref(**metadata: str) -> ScaledObjectRef:
    return ScaledObjectRef(name="vllm", namespace="models", scalerMetadata=GOOD | metadata)


@pytest.fixture
def keda() -> Iterator[ExternalScalerStub]:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever)
    thread.start()

    async def start() -> tuple[grpc.aio.Server, int]:
        server = grpc.aio.server()
        add_ExternalScalerServicer_to_server(Scaler(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        return server, port

    server, port = asyncio.run_coroutine_threadsafe(start(), loop).result()
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        yield ExternalScalerStub(channel)
    asyncio.run_coroutine_threadsafe(server.stop(None), loop).result()
    loop.call_soon_threadsafe(loop.stop)
    thread.join()
    loop.close()


class Pods:
    def __init__(self) -> None:
        self.samples: dict[str, PodSample | None] | ConnectionError = {"10.0.0.1:8000": PodSample(0, 0, 0)}
        self.asked: list[tuple[str, str, int]] = []
        self.now = 100.0

    async def read(self, name: str, namespace: str, port: int) -> dict[str, PodSample | None]:
        self.asked.append((name, namespace, port))
        if isinstance(self.samples, ConnectionError):
            raise self.samples
        return self.samples


@pytest.fixture
def pods(monkeypatch: pytest.MonkeyPatch) -> Pods:
    pods = Pods()
    monkeypatch.setattr(service, "read_pods", pods.read)
    monkeypatch.setattr(service, "time", SimpleNamespace(monotonic=lambda: pods.now))
    return pods


def load(keda: ExternalScalerStub, **metadata: str) -> float:
    response = keda.GetMetrics(GetMetricsRequest(scaledObjectRef=ref(**metadata), metricName=METRIC))
    (value,) = response.metricValues
    assert value.metricName == METRIC
    return float(value.metricValueFloat)


def test_the_hpa_gets_the_load_as_metric_and_the_target_load_as_target(keda: ExternalScalerStub, pods: Pods) -> None:
    (spec,) = keda.GetMetricSpec(ref(targetLoad="0.5")).metricSpecs
    assert (spec.metricName, spec.targetSizeFloat) == (METRIC, 0.5)

    assert load(keda, targetLoad="0.5") == 0.5
    for tokens in (15_000, 30_000, 45_000):
        pods.now += 15
        pods.samples = {"10.0.0.1:8000": PodSample(60, tokens, tokens / 1_000)}
        metric = load(keda, targetLoad="0.5")
    assert metric == pytest.approx(105_000 / 55 / 1_000)
    assert set(pods.asked) == {("vllm-pods", "models", 8000)}


def test_two_questions_in_a_row_are_answered_with_one_reading(keda: ExternalScalerStub, pods: Pods) -> None:
    load(keda)
    pods.now += 5
    load(keda)
    assert len(pods.asked) == 1
    pods.now += 5
    load(keda)
    assert len(pods.asked) == 2


def test_a_changed_setting_applies_at_once(keda: ExternalScalerStub, pods: Pods) -> None:
    load(keda)
    load(keda, port="9000")
    assert [port for *_, port in pods.asked] == [8000, 9000]


def test_bad_settings_are_explained_by_get_metrics(keda: ExternalScalerStub, pods: Pods) -> None:
    assert keda.GetMetricSpec(ref(targetWaitSeconds="soon")).metricSpecs[0].targetSizeFloat == Settings.target_load
    with pytest.raises(grpc.RpcError) as error:
        load(keda, targetWaitSeconds="soon")
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert error.value.details() == "targetWaitSeconds must be a number from 1 to 3600, not 'soon'"


def test_no_answer_is_an_error_and_not_a_zero(keda: ExternalScalerStub, pods: Pods) -> None:
    load(keda)
    pods.now += 15
    pods.samples = ConnectionError("none of the 3 pods behind vllm-pods.models.svc answered")
    with pytest.raises(grpc.RpcError) as error:
        load(keda)
    assert error.value.code() == grpc.StatusCode.UNAVAILABLE
    assert error.value.details() == "none of the 3 pods behind vllm-pods.models.svc answered"


def test_a_deployment_is_always_active(keda: ExternalScalerStub) -> None:
    assert keda.IsActive(ref()).result is True
    stream = keda.StreamIsActive(ref(), timeout=0.5)
    assert next(stream).result is True
    with pytest.raises(grpc.RpcError) as error:
        next(stream)
    assert error.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED


def test_the_optional_stream_is_declared_as_missing(keda: ExternalScalerStub) -> None:
    with pytest.raises(grpc.RpcError) as error:
        next(keda.StreamMetricSpec(ref()))
    assert error.value.code() == grpc.StatusCode.UNIMPLEMENTED


def test_settings_have_defaults() -> None:
    assert read_settings(GOOD) == Settings("vllm-pods", port=8000, target_wait=10.0, target_load=0.7)
    assert read_settings(GOOD | {"port": "9000", "targetWaitSeconds": "2.5", "targetLoad": "0.8"}) == Settings(
        "vllm-pods", port=9000, target_wait=2.5, target_load=0.8
    )


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"service": ""}, "service must be the name of the headless Service of the vLLM pods, not ''"),
        ({"service": "vllm-pods.other-team"}, "service must be the name"),
        ({"service": "10.0.0.1"}, "service must be the name"),
        ({"service": "vllm/pods"}, "service must be the name"),
        ({"port": "0"}, "port must be a whole number from 1 to 65535, not '0'"),
        ({"port": "80.5"}, "port must be"),
        ({"targetWaitSeconds": "0"}, "targetWaitSeconds must be a number from 1 to 3600, not '0'"),
        ({"targetWaitSeconds": "nan"}, "targetWaitSeconds must be"),
        ({"targetLoad": "70"}, "targetLoad must be a number from 0.1 to 1, not '70'"),
        ({"targetWait": "10"}, "unknown setting targetWait; the settings are service, port, targetWaitSeconds"),
    ],
)
def test_bad_settings(metadata: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match="^" + message.replace(".", r"\.")):
        read_settings(GOOD | metadata)
