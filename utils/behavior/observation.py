"""Behavior-aware observation helpers for Stage 3A.

This module only appends optional behavior heterogeneity features to
observations. It does not change reward, action, or algorithm logic.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np


DEFAULT_BEHAVIOR_STATE_FEATURES = [
    "calm_share",
    "neutral_share",
    "aggressive_share",
    "behavior_entropy",
]

DEFAULT_BEHAVIOR = {
    "calm_share": 1.0 / 3.0,
    "neutral_share": 1.0 / 3.0,
    "aggressive_share": 1.0 / 3.0,
    "behavior_entropy": math.log(3.0),
    "dominant_style": "neutral",
    "total_trip_count": 0,
}


def is_behavior_state_enabled(config: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(config, Mapping):
        return False
    behavior_data = config.get("behavior_data", {})
    behavior_state = config.get("behavior_state", {})
    return _config_bool(behavior_data.get("enabled", False)) and _config_bool(
        behavior_state.get("enabled", False)
    )


def behavior_state_feature_dim(config: Optional[Mapping[str, Any]]) -> int:
    if not is_behavior_state_enabled(config):
        return 0
    return len(_behavior_state_features(config))


def append_behavior_features_to_observation(
    observation: Any,
    intersection_id: str,
    sim_time: Any,
    behavior_provider: Any,
    config: Optional[Mapping[str, Any]],
) -> Any:
    """Return an observation copy with optional behavior features appended."""
    if not is_behavior_state_enabled(config):
        return _copy_observation(observation)

    behavior = get_behavior_or_default_with_config(behavior_provider, intersection_id, sim_time, config)
    features = _behavior_vector(behavior, config)

    if isinstance(observation, np.ndarray):
        return np.concatenate([observation.copy(), np.asarray(features, dtype=float)])
    if isinstance(observation, list):
        return list(observation) + features
    if isinstance(observation, tuple):
        return tuple(list(observation) + features)
    if isinstance(observation, dict):
        copied = copy.deepcopy(observation)
        copied["behavior"] = list(features)
        return copied
    return np.concatenate([np.asarray(observation).copy(), np.asarray(features, dtype=float)])


def _behavior_state_features(config: Mapping[str, Any]) -> List[str]:
    behavior_state = config.get("behavior_state", {})
    features = behavior_state.get("features", DEFAULT_BEHAVIOR_STATE_FEATURES)
    if not isinstance(features, Iterable) or isinstance(features, (str, bytes)):
        return list(DEFAULT_BEHAVIOR_STATE_FEATURES)
    return [str(feature) for feature in features]


def _behavior_vector(behavior: Mapping[str, Any], config: Mapping[str, Any]) -> List[float]:
    behavior_state = config.get("behavior_state", {})
    normalize_entropy = _config_bool(behavior_state.get("normalize_entropy", True), True)
    values = []
    for feature in _behavior_state_features(config):
        if feature == "behavior_entropy_norm":
            values.append(_normalized_entropy(behavior.get("behavior_entropy", math.log(3.0))))
        elif feature == "behavior_entropy" and normalize_entropy:
            values.append(_normalized_entropy(behavior.get("behavior_entropy", math.log(3.0))))
        elif feature == "dominant_style":
            continue
        else:
            values.append(float(behavior.get(feature, DEFAULT_BEHAVIOR.get(feature, 0.0))))
    return values


def _get_behavior_or_default(behavior_provider: Any, intersection_id: str, sim_time: Any) -> Dict[str, Any]:
    if behavior_provider is None:
        return dict(DEFAULT_BEHAVIOR)
    try:
        behavior = behavior_provider.get_behavior(intersection_id, sim_time)
    except Exception:
        return dict(DEFAULT_BEHAVIOR)
    if not isinstance(behavior, Mapping):
        return dict(DEFAULT_BEHAVIOR)
    result = dict(DEFAULT_BEHAVIOR)
    result.update(behavior)
    return result


def get_behavior_or_default_with_config(
    behavior_provider: Any,
    intersection_id: str,
    sim_time: Any,
    config: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if behavior_provider is None:
        return dict(DEFAULT_BEHAVIOR)
    try:
        perturb_cfg = (config or {}).get("behavior_perturbation", {})
        enabled = False
        if isinstance(perturb_cfg, Mapping):
            raw_enabled = perturb_cfg.get("enabled", False)
            enabled = raw_enabled if isinstance(raw_enabled, bool) else str(raw_enabled).lower() in ("1", "true", "yes", "on")
        if enabled:
            from utils.behavior.behavior_perturbation import get_behavior_with_perturbation

            behavior = get_behavior_with_perturbation(behavior_provider, intersection_id, sim_time, config or {})
        else:
            behavior = behavior_provider.get_behavior(intersection_id, sim_time)
    except Exception:
        return dict(DEFAULT_BEHAVIOR)
    if not isinstance(behavior, Mapping):
        return dict(DEFAULT_BEHAVIOR)
    result = dict(DEFAULT_BEHAVIOR)
    result.update(behavior)
    return result


def _copy_observation(observation: Any) -> Any:
    if isinstance(observation, np.ndarray):
        return observation.copy()
    if isinstance(observation, list):
        return list(observation)
    if isinstance(observation, tuple):
        return tuple(observation)
    if isinstance(observation, dict):
        return copy.deepcopy(observation)
    return copy.copy(observation)


def _normalized_entropy(value: Any) -> float:
    return max(0.0, min(1.0, float(value) / math.log(3.0)))


def _config_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")
