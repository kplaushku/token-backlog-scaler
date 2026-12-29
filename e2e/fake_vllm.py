"""Stand-in for vLLM: the replica model of sim/ in real time."""

import json
import os
import signal
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, HistogramMetricFamily, Metric

from sim.replica import Replica, ReplicaModel, Request

MODEL = ReplicaModel(prompt_tokens_per_second=2_000, decode_step_seconds=0.02, max_running=32)
LABELS = ("engine", "model_name")
VALUES = ("0", "fake")


class Engine:
    def __init__(self) -> None:
        self.replica = Replica(MODEL, time.monotonic())
        self.lock = threading.Lock()

    def complete(self, prompt: int, output: int) -> None:
        now = time.monotonic()
        request = Request(now, prompt, output)
        with self.lock:
            self.replica.advance(now)
            self.replica.submit(request, now)
        while request.finished is None:
            time.sleep(0.05)
            with self.lock:
                self.replica.advance(time.monotonic())

    def collect(self) -> Iterator[Metric]:
        with self.lock:
            self.replica.advance(time.monotonic())
            replica = self.replica
            waiting = GaugeMetricFamily("vllm:num_requests_waiting", "Requests waiting", labels=LABELS)
            waiting.add_metric(VALUES, len(replica.waiting))
            running = GaugeMetricFamily("vllm:num_requests_running", "Requests running", labels=LABELS)
            running.add_metric(VALUES, replica.running)
            tokens = CounterMetricFamily(
                "vllm:prompt_tokens_by_source", "Prompt tokens by source", labels=(*LABELS, "source")
            )
            tokens.add_metric((*VALUES, "local_compute"), replica.prompt_tokens)
            first = HistogramMetricFamily("vllm:time_to_first_token_seconds", "Time to first token", labels=LABELS)
            first.add_metric(VALUES, [("+Inf", replica.first_tokens)], sum_value=0)
        yield from (waiting, running, tokens, first)


class Handler(BaseHTTPRequestHandler):
    engine = Engine()
    registry = CollectorRegistry()
    registry.register(engine)

    def do_GET(self) -> None:
        self.reply(generate_latest(self.registry) if self.path == "/metrics" else b"ok")

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.engine.complete(len(body["prompt"]), body["max_tokens"])
        self.reply(b"{}")

    def reply(self, content: bytes) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *_: Any) -> None:
        pass


class Server(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = False


def main() -> None:
    time.sleep(float(os.environ.get("COLD_START_SECONDS", "0")))
    with Server(("", 8000), Handler) as server:
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
        server.serve_forever()


if __name__ == "__main__":
    main()
