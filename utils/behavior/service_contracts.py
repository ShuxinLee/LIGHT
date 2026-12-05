"""H21 metric adapter and explicitly censored movement labels."""
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
import math
import numpy as np


def scheme_a_from_lanes(
    incoming_roads: Sequence[Sequence[str]], outgoing_roads: Sequence[Sequence[str]],
    stopped: Mapping[str, float], counts: Mapping[str, float],
    alpha: float = 1., beta: float = 1., clip: float | None = 200.,
) -> np.float32:
    """Base reward only; preserve road averaging and float32 output of generator."""
    if not incoming_roads or any(not road for road in (*incoming_roads, *outgoing_roads)):
        raise ValueError('Empty road mapping')
    lanes = [lane for road in (*incoming_roads, *outgoing_roads) for lane in road]
    incoming = [lane for road in incoming_roads for lane in road]
    values = [counts[lane] for lane in lanes] + [stopped[lane] for lane in incoming]
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError('Invalid lane metrics')
    if any(stopped[lane] > counts[lane] for lane in incoming):
        raise ValueError('Stopped count exceeds vehicle count')
    if not all(math.isfinite(v) for v in (alpha, beta)) or (clip is not None and not math.isfinite(clip)):
        raise ValueError('Nonfinite reward parameter')
    q = float(np.mean([np.mean([stopped[lane] for lane in road]) for road in incoming_roads]))
    pressure = sum(counts[lane] for lane in incoming) - sum(
        counts[lane] for road in outgoing_roads for lane in road)
    reward = -alpha*q - beta*abs(pressure)/max(1, len(lanes))
    if clip is not None and clip > 0:
        reward = float(np.clip(reward, -clip, clip))
    return np.float32(reward)


@dataclass(frozen=True)
class ServiceLabel:
    rate: float | None
    eligible: bool
    reasons: tuple[str, ...]


def service_label(
    *, start: float, end: float, feature_times: Sequence[float], discharge_count: int,
    green_throughout: bool, demand_available_throughout: bool,
    downstream_unblocked_throughout: bool, crossing_coverage_complete: bool,
) -> ServiceLabel:
    """Eligibility flags must be measured; this function does not infer them."""
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError('Invalid interval')
    if isinstance(discharge_count, bool) or not isinstance(discharge_count, int) or discharge_count < 0:
        raise ValueError('Discharge must be a nonnegative integer')
    if not feature_times or any(not math.isfinite(t) or t > start for t in feature_times):
        raise ValueError('Missing or noncausal features')
    flags = (green_throughout, demand_available_throughout,
             downstream_unblocked_throughout, crossing_coverage_complete)
    if any(not isinstance(flag, bool) for flag in flags):
        raise ValueError('Eligibility must be explicit boolean')
    reasons = tuple(name for name, flag in zip(
        ('red_or_transition', 'demand_censored', 'receiving_censored', 'crossing_unobserved'), flags) if not flag)
    return ServiceLabel(None if reasons else discharge_count/(end-start), not reasons, reasons)
