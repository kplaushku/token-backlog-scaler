"""Replica calculation of the HPA controller (Kubernetes v1.34.2) for one external metric."""

import math
from dataclasses import dataclass, field

POLICY_SECONDS = 15


def milli(value: float) -> int:
    """KEDA uses three decimals"""
    return round(float(f"{value:.3f}") * 1000)


@dataclass
class Autoscaler:
    min_replicas: int = 1
    max_replicas: int = 20
    tolerance: float = 0.1
    scale_down_window: float = 300.0
    _recommendations: list[tuple[float, int]] = field(default_factory=list)
    _changes: list[tuple[float, int]] = field(default_factory=list)

    def desired(self, now: float, replicas: int, metric: float, target: float) -> int:
        if not self._recommendations:
            self._recommendations.append((now, replicas))
        proposed = replicas
        ratio = milli(metric) / (milli(target) * replicas)
        if not 1 - self.tolerance <= ratio <= 1 + self.tolerance:
            proposed = math.ceil(milli(metric) / milli(target))

        self._recommendations = [r for r in self._recommendations if r[0] > now - self.scale_down_window]
        highest_recent = max([proposed, *(count for _, count in self._recommendations)])
        self._recommendations.append((now, proposed))
        stabilized = proposed if proposed > replicas else min(replicas, highest_recent)

        self._changes = [c for c in self._changes if c[0] > now - POLICY_SECONDS]
        at_period_start = replicas - sum(change for _, change in self._changes)
        ceiling = max(replicas, at_period_start + 4, at_period_start * 2)
        new = max(self.min_replicas, min(stabilized, self.max_replicas, ceiling))
        if new != replicas:
            self._changes.append((now, new - replicas))
        return new
