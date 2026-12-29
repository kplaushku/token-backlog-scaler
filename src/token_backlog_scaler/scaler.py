"""KEDA external scaler service."""

import asyncio
import logging
import math
import re
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any

import grpc

from token_backlog_scaler.externalscaler_pb2 import (
    GetMetricSpecResponse,
    GetMetricsRequest,
    GetMetricsResponse,
    IsActiveResponse,
    MetricSpec,
    MetricValue,
    ScaledObjectRef,
)
from token_backlog_scaler.externalscaler_pb2_grpc import ExternalScalerServicer
from token_backlog_scaler.planner import Decision, Planner
from token_backlog_scaler.vllm import read_pods

type Context = grpc.aio.ServicerContext[Any, Any]

log = logging.getLogger(__name__)

METRIC = "vllm-token-load"
# shorter intervals are too noisy
SHORTEST_INTERVAL = 10.0


@dataclass(frozen=True)
class Settings:
    service: str
    port: int = 8000
    target_wait: float = 10.0
    target_load: float = 0.7


def read_settings(metadata: Mapping[str, str]) -> Settings:
    ours = ("service", "port", "targetWaitSeconds", "targetLoad")
    unknown = sorted(set(metadata) - {*ours, "scalerAddress", "enableTLS", "unsafeSsl"})
    if unknown:
        raise ValueError(f"unknown setting {', '.join(unknown)}; the settings are {', '.join(ours)}")
    service = metadata.get("service", "")
    if not re.fullmatch(r"[a-z]([-a-z0-9]{0,61}[a-z0-9])?", service):
        raise ValueError(f"service must be the name of the headless Service of the vLLM pods, not {service!r}")
    port = metadata.get("port", str(Settings.port))
    if not (port.isascii() and port.isdecimal() and 1 <= int(port) <= 65_535):
        raise ValueError(f"port must be a whole number from 1 to 65535, not {port!r}")
    return Settings(
        service,
        int(port),
        _number(metadata, "targetWaitSeconds", Settings.target_wait, 1, 3_600),
        _number(metadata, "targetLoad", Settings.target_load, 0.1, 1),
    )


def _number(metadata: Mapping[str, str], name: str, default: float, low: float, high: float) -> float:
    text = metadata.get(name, str(default))
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}, not {text!r}")
    return value


class _Deployment:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.planner = Planner(settings.target_wait, settings.target_load)
        self.lock = asyncio.Lock()
        self.decided_at = -math.inf
        self.decision: Decision | None = None


class Scaler(ExternalScalerServicer):
    def __init__(self) -> None:
        self._deployments: dict[tuple[str, str], _Deployment] = {}

    async def IsActive(self, request: ScaledObjectRef, context: Context) -> IsActiveResponse:
        """Always true, scaling from zero is not supported."""
        return IsActiveResponse(result=True)

    async def StreamIsActive(self, request: ScaledObjectRef, context: Context) -> AsyncIterator[IsActiveResponse]:
        yield IsActiveResponse(result=True)
        await asyncio.Event().wait()  # KEDA expects the stream to stay open

    async def GetMetricSpec(self, request: ScaledObjectRef, context: Context) -> GetMetricSpecResponse:
        """Invalid settings are reported by GetMetrics, KEDA hides the errors of this call."""
        try:
            target = read_settings(request.scalerMetadata).target_load
        except ValueError:
            target = Settings.target_load
        return GetMetricSpecResponse(metricSpecs=[MetricSpec(metricName=METRIC, targetSizeFloat=target)])

    async def GetMetrics(self, request: GetMetricsRequest, context: Context) -> GetMetricsResponse:
        try:
            decision = await self._decide(request.scaledObjectRef)
        except ValueError as error:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        except LookupError as error:
            # on an error the HPA keeps the current replicas
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(error))
        return GetMetricsResponse(metricValues=[MetricValue(metricName=METRIC, metricValueFloat=decision.load)])

    async def _decide(self, ref: ScaledObjectRef) -> Decision:
        settings = read_settings(ref.scalerMetadata)
        deployment = self._deployments.get((ref.namespace, ref.name))
        if deployment is None or deployment.settings != settings:
            deployment = self._deployments[ref.namespace, ref.name] = _Deployment(settings)
        async with deployment.lock:
            now = time.monotonic()
            if deployment.decision is None or now - deployment.decided_at >= SHORTEST_INTERVAL:
                pods = await read_pods(settings.service, ref.namespace, settings.port)
                deployment.decision = deployment.planner.observe(now, pods)
                deployment.decided_at = now
                _explain(ref, settings, len(pods), deployment.decision)
            return deployment.decision


def _explain(ref: ScaledObjectRef, settings: Settings, pods: int, decision: Decision) -> None:
    log.info(
        "%s/%s: %d pods (%d silent), %d requests waiting, %.0f tokens/s needed, %s per replica, load %.2f, wants %d",
        ref.namespace,
        ref.name,
        pods,
        decision.silent,
        decision.waiting,
        decision.needed,
        "unknown" if decision.throughput is None else f"{decision.throughput:.0f}",
        decision.load,
        math.ceil(round(decision.load / settings.target_load, 3)),
    )
