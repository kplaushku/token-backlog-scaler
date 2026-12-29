import asyncio
import contextlib
import socket
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from token_backlog_scaler import vllm
from token_backlog_scaler.planner import PodSample
from token_backlog_scaler.vllm import parse, read_pods

CAPTURED = (Path(__file__).parent / "data/vllm-0.36.0-metrics.txt").read_text()


def page(waiting: float = 1, computed: float = 2_000, first_tokens: float = 2, engine: int = 0) -> str:
    labels = f'engine="{engine}",model_name="a}}b"'
    return (
        f"# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting{{{labels}}} {waiting}\n"
        f'vllm:num_requests_waiting_by_reason{{{labels},reason="capacity"}} {waiting}\n'
        f'vllm:prompt_tokens_by_source_total{{{labels},source="local_compute"}} {computed}\n'
        f'vllm:prompt_tokens_by_source_total{{{labels},source="local_cache_hit"}} 77000\n'
        f"vllm:time_to_first_token_seconds_count{{{labels}}} {first_tokens}\n"
    )


def test_a_page_captured_from_vllm() -> None:
    assert parse(CAPTURED) == PodSample(waiting=6, prompt_tokens=1_000, first_tokens=4)


def test_the_captured_page_shows_why_the_prompt_histogram_is_not_used() -> None:
    lines = CAPTURED.splitlines()
    labels = '{engine="0",model_name="facebook/opt-125m"}'
    assert f"vllm:request_prompt_tokens_count{labels} 2.0" in lines
    assert f"vllm:request_prompt_tokens_sum{labels} 300.0" in lines


def test_tokens_from_the_prefix_cache_are_not_work() -> None:
    assert "77000" in page()
    assert parse(page(computed=32)).prompt_tokens == 32


def test_the_engines_of_a_pod_add_up() -> None:
    assert parse(page(1, 2_000, 2, engine=0) + page(3, 500, 1, engine=1)) == PodSample(4, 2_500, 3)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "the page has no vllm:num_requests_waiting, vllm:prompt_tokens_by_source_total, vllm:time_to_first"),
        ("<html>It works!</html>", "the page has no vllm:num_requests_waiting"),
        (page().replace("local_compute", "disk"), "the page has no vllm:prompt_tokens_by_source_total$"),
        (page(waiting=float("nan")), "impossible values"),
        (page(computed=-1), "impossible values"),
    ],
)
def test_pages_that_are_not_from_vllm(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse(text)


Answer = Callable[[BaseHTTPRequestHandler], None]


def answers(text: str, status: int = 200) -> Answer:
    def answer(request: BaseHTTPRequestHandler) -> None:
        request.send_response(status)
        request.end_headers()
        request.wfile.write(text.encode())

    return answer


def hangs(_request: BaseHTTPRequestHandler) -> None:
    time.sleep(1)


def drips(request: BaseHTTPRequestHandler) -> None:
    request.send_response(200)
    request.end_headers()
    with contextlib.suppress(OSError):
        while True:
            request.wfile.write(b"#")
            time.sleep(0.02)


def redirects(request: BaseHTTPRequestHandler) -> None:
    if request.path == "/elsewhere":
        answers(page())(request)
    request.send_response(302)
    request.send_header("Location", "/elsewhere")
    request.end_headers()


class Pod(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, family: socket.AddressFamily, host: str, port: int) -> None:
        self.address_family = family
        self.answer = answers(page())
        super().__init__((host, port), Handler)
        threading.Thread(target=self.serve_forever, args=(0.01,), daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    server: Pod

    def do_GET(self) -> None:
        self.server.answer(self)

    def log_message(self, *_: Any) -> None:
        pass


@pytest.fixture
def two_pods(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Pod, Pod]]:
    first = Pod(socket.AF_INET, "127.0.0.1", 0)
    second = Pod(socket.AF_INET6, "::1", first.server_port)

    real = socket.getaddrinfo

    def resolve(host: str, port: int, *args: Any, **kwargs: Any) -> list[tuple[Any, ...]]:
        if host == "vllm-pods.models.svc":
            return [*real("127.0.0.1", port, *args, **kwargs), *real("::1", port, *args, **kwargs)]
        if host.endswith(".svc"):
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return [*real(host, port, *args, **kwargs)]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(vllm, "TIMEOUT", 0.2)
    yield first, second
    for pod in (first, second):
        pod.shutdown()
        pod.server_close()


def read(pods: tuple[Pod, Pod], service: str = "vllm-pods") -> list[PodSample | None]:
    port = pods[0].server_port
    found = asyncio.run(read_pods(service, "models", port))
    return [found[f"127.0.0.1:{port}"], found[f"[::1]:{port}"]]


def test_every_pod_behind_the_service_is_read(two_pods: tuple[Pod, Pod]) -> None:
    two_pods[1].answer = answers(page(waiting=7))
    assert read(two_pods) == [PodSample(1, 2_000, 2), PodSample(7, 2_000, 2)]


@pytest.mark.parametrize(
    "answer",
    [hangs, drips, redirects, answers("busy", 503), answers("<html/>"), answers(page() + "#" * 1_000)],
    ids=["hangs", "drips", "redirects", "error", "not vllm", "too large"],
)
def test_a_pod_that_does_not_answer_is_none(
    two_pods: tuple[Pod, Pod], answer: Answer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vllm, "LARGEST_PAGE", 1_000)
    two_pods[1].answer = answer
    began = time.monotonic()
    assert read(two_pods) == [PodSample(1, 2_000, 2), None]
    assert time.monotonic() - began < 0.6


def test_no_answer_at_all_is_an_error(two_pods: tuple[Pod, Pod]) -> None:
    for pod in two_pods:
        pod.answer = answers("busy", 503)
    with pytest.raises(
        ConnectionError, match=r"none of the 2 pods behind vllm-pods\.models\.svc answered.*is \d+ the port"
    ):
        read(two_pods)


def test_no_pod_at_all_is_an_error(two_pods: tuple[Pod, Pod]) -> None:
    with pytest.raises(ConnectionError, match=r"other\.models\.svc has no address \(Name or service not known\)"):
        read(two_pods, service="other")
