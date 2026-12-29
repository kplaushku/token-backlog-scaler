"""Reads the metrics of the vLLM pods behind a headless Service."""

import asyncio
import http.client
import logging
import math
import socket
import urllib.request

from prometheus_client.parser import text_string_to_metric_families

from token_backlog_scaler.planner import PodSample

log = logging.getLogger(__name__)

WAITING = "vllm:num_requests_waiting"
# without tokens from the prefix cache
PROMPT_TOKENS = "vllm:prompt_tokens_by_source_total"
COMPUTED = "local_compute"
# moves together with the token counter, unlike vllm:request_prompt_tokens
FIRST_TOKENS = "vllm:time_to_first_token_seconds_count"
NAMES = (WAITING, PROMPT_TOKENS, FIRST_TOKENS)

# KEDA gives up after 3 seconds
TIMEOUT = 2.0
LARGEST_PAGE = 8 * 1024 * 1024


async def read_pods(service: str, namespace: str, port: int) -> dict[str, PodSample | None]:
    """None for pods that do not answer. Raises ConnectionError if there is none."""
    host = f"{service}.{namespace}.svc"
    try:
        found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as error:
        raise LookupError(f"no ready pod behind {host}: {error.strerror}") from error
    ips = sorted({str(address[0]) for *_, address in found})
    addresses = [f"[{ip}]:{port}" if ":" in ip else f"{ip}:{port}" for ip in ips]
    samples = dict(zip(addresses, await asyncio.gather(*map(_read_pod, addresses)), strict=True))
    if not any(samples.values()):
        raise LookupError(f"none of the {len(samples)} pods behind {host} answered with vLLM metrics on port {port}")
    return samples


async def _read_pod(address: str) -> PodSample | None:
    try:
        async with asyncio.timeout(TIMEOUT):
            return parse(await asyncio.to_thread(_fetch, address))
    except (OSError, http.client.HTTPException, ValueError) as error:
        log.warning("no answer from %s: %s", address, str(error) or type(error).__name__)
        return None


def _fetch(address: str) -> str:
    with urllib.request.urlopen(f"http://{address}/metrics", timeout=TIMEOUT) as response:
        page: bytes = response.read(LARGEST_PAGE + 1)
    if len(page) > LARGEST_PAGE:
        raise ValueError(f"the page is larger than {LARGEST_PAGE} bytes")
    return page.decode()


def parse(page: str) -> PodSample:
    lines = [line for line in page.splitlines() if line.startswith(NAMES)]
    totals: dict[str, float] = {}
    for family in text_string_to_metric_families("\n".join(lines)):
        for sample in family.samples:
            if sample.name in NAMES and sample.labels.get("source", COMPUTED) == COMPUTED:
                totals[sample.name] = totals.get(sample.name, 0.0) + sample.value
    missing = [name for name in NAMES if name not in totals]
    if missing:
        raise ValueError(f"the page has no {', '.join(missing)}")
    if not all(math.isfinite(value) and value >= 0 for value in totals.values()):
        raise ValueError(f"the page has impossible values: {totals}")
    return PodSample(totals[WAITING], totals[PROMPT_TOKENS], totals[FIRST_TOKENS])
