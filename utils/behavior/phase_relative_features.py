"""Compact current-membership phase contrast, not calibrated driving styles."""
import math


def phase_vector(traffic: dict, history: dict, enabled: bool) -> list[float]:
    count = int(history['sample_count'])
    if count < 0 or count != history['sample_count']:
        raise ValueError('Invalid sample count')
    mean = history['acceleration_mean']
    if count and (mean is None or not math.isfinite(float(mean))):
        raise ValueError('Missing or invalid available history')
    values = [float(traffic[k]) for k in ('queue','count','mean_speed','downstream_count')]
    values += [float(count > 0), float(count), float(mean) if count and enabled else 0.]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Nonfinite phase input')
    return values


def phase_contrast(traffic: list[dict], history: list[dict], action: int, baseline: int, enabled: bool) -> list[float]:
    if len(traffic) != 4 or len(history) != 4 or action not in range(4) or baseline not in range(4):
        raise ValueError('Unsupported phase schema')
    a = phase_vector(traffic[action], history[action], enabled)
    b = phase_vector(traffic[baseline], history[baseline], enabled)
    return [x-y for x,y in zip(a,b)]
