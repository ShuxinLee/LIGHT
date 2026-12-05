"""Strict pre-action schema for matched traffic/history value-model inputs."""
from __future__ import annotations
import math


def build_features(record: dict, candidate: int, use_history: bool) -> list[float]:
    if len(record['phase_traffic']) != 4 or candidate not in range(4):
        raise ValueError('Unsupported action schema')
    if record['current_phase'] not in range(4):
        raise ValueError('Unsupported current phase')
    decision = float(record['decision_time'])
    times = [float(record['traffic_timestamp']), float(record['history_timestamp'])]
    if not math.isfinite(decision) or any(not math.isfinite(t) or t > decision for t in times):
        raise ValueError('Nonfinite timestamp or future information')
    keys = ('queue', 'count', 'mean_speed', 'downstream_count')
    x = [float(p[k]) for p in record['phase_traffic'] for k in keys]
    x += [float(record['current_phase'] == i) for i in range(4)]
    x += [float(candidate == i) for i in range(4)]
    h = record['history']
    availability = [float(h[k]) for k in ('available_fraction', 'sample_count', 'span')]
    if not 0 <= availability[0] <= 1 or min(availability[1:]) < 0:
        raise ValueError('Invalid history availability')
    x += availability
    behavior = [float(h[k]) for k in ('accel_mean', 'accel_std', 'deceleration_share')] + [0.]*3
    if not all(math.isfinite(v) for v in x + behavior):
        raise ValueError('Nonfinite feature')
    if behavior[1] < 0 or not 0 <= behavior[2] <= 1:
        raise ValueError('Invalid history statistics')
    return x + (behavior if use_history else [0.]*6)
