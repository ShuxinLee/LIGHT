"""Behavior-aware reward helpers for Stage 3B.

This module only adds optional reward adjustment utilities. It does not change
action space, observation construction, or algorithm logic.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Mapping, Optional

import numpy as np


DEFAULT_BEHAVIOR = {
    "calm_share": 1.0 / 3.0,
    "neutral_share": 1.0 / 3.0,
    "aggressive_share": 1.0 / 3.0,
    "behavior_entropy": math.log(3.0),
    "dominant_style": "neutral",
    "total_trip_count": 0,
}


def is_behavior_reward_enabled(config: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(config, Mapping):
        return False
    behavior_data = config.get("behavior_data", {})
    behavior_reward = config.get("behavior_reward", {})
    return _config_bool(behavior_data.get("enabled", False)) and _config_bool(
        behavior_reward.get("enabled", False)
    )


def compute_behavior_risk_weight(
    behavior: Optional[Mapping[str, Any]],
    config: Optional[Mapping[str, Any]],
) -> float:
    behavior_values = dict(DEFAULT_BEHAVIOR)
    if isinstance(behavior, Mapping):
        behavior_values.update(behavior)

    reward_cfg = _reward_config(config)
    aggressive_share = float(behavior_values.get("aggressive_share", 1.0 / 3.0))
    entropy = float(behavior_values.get("behavior_entropy", math.log(3.0)))
    if _config_bool(reward_cfg.get("normalize_entropy", True), True):
        entropy_value = _normalized_entropy(entropy)
    else:
        entropy_value = entropy

    behavior_risk = (
        float(reward_cfg.get("lambda_aggressive", 0.2)) * aggressive_share
        + float(reward_cfg.get("lambda_entropy", 0.1)) * entropy_value
    )
    risk_weight = 1.0 + behavior_risk

    if _config_bool(reward_cfg.get("clip_risk_weight", True), True):
        risk_weight = float(
            np.clip(
                risk_weight,
                float(reward_cfg.get("min_risk_weight", 1.0)),
                float(reward_cfg.get("max_risk_weight", 1.5)),
            )
        )
    return float(risk_weight)


def apply_behavior_reward(
    base_reward: Any,
    behavior: Optional[Mapping[str, Any]],
    config: Optional[Mapping[str, Any]],
    congestion_measure: Optional[Any] = None,
) -> Any:
    """Return a behavior-adjusted reward copy.

    Negative rewards are treated as congestion costs and multiplied by the
    behavior risk weight. Non-negative rewards are kept unchanged to avoid
    amplifying positive benefits without an explicit reward-direction contract.
    """
    if not is_behavior_reward_enabled(config):
        return _copy_reward(base_reward)

    risk_weight = compute_behavior_risk_weight(behavior, config)
    return _adjust_reward_value(base_reward, risk_weight, congestion_measure)


def apply_behavior_reward_for_intersection(
    base_reward: Any,
    intersection_id: str,
    sim_time: Any,
    behavior_provider: Any,
    config: Optional[Mapping[str, Any]],
    congestion_measure: Optional[Any] = None,
) -> Any:
    if not is_behavior_reward_enabled(config) or behavior_provider is None:
        return _copy_reward(base_reward)
    behavior = _get_behavior_or_default(behavior_provider, intersection_id, sim_time)
    return apply_behavior_reward(base_reward, behavior, config, congestion_measure)


def behavior_reward_components(
    base_reward: Any,
    adjusted_reward: Any,
    behavior: Optional[Mapping[str, Any]],
    config: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not is_behavior_reward_enabled(config):
        return {}
    behavior_values = dict(DEFAULT_BEHAVIOR)
    if isinstance(behavior, Mapping):
        behavior_values.update(behavior)
    entropy = float(behavior_values.get("behavior_entropy", math.log(3.0)))
    entropy_norm = _normalized_entropy(entropy)
    return {
        "base_reward": _to_loggable(base_reward),
        "risk_weight": compute_behavior_risk_weight(behavior_values, config),
        "behavior_adjusted_reward": _to_loggable(adjusted_reward),
        "aggressive_share": float(behavior_values.get("aggressive_share", 1.0 / 3.0)),
        "entropy_norm": entropy_norm,
    }


def _adjust_reward_value(value: Any, risk_weight: float, congestion_measure: Optional[Any]) -> Any:
    if isinstance(value, np.ndarray):
        copied = value.copy()
        return np.where(copied < 0.0, copied * risk_weight, copied)
    if isinstance(value, list):
        return [_adjust_reward_value(item, risk_weight, congestion_measure) for item in value]
    if isinstance(value, tuple):
        return tuple(_adjust_reward_value(item, risk_weight, congestion_measure) for item in value)
    if isinstance(value, dict):
        return {
            key: _adjust_reward_value(item, risk_weight, congestion_measure)
            for key, item in value.items()
        }
    numeric = float(value)
    if numeric < 0.0:
        return numeric * risk_weight
    if congestion_measure is not None and float(congestion_measure) > 0 and numeric == 0.0:
        return numeric
    return _copy_reward(value)


def _get_behavior_or_default(behavior_provider: Any, intersection_id: str, sim_time: Any) -> Dict[str, Any]:
    try:
        behavior = behavior_provider.get_behavior(intersection_id, sim_time)
    except Exception:
        behavior = None
    result = dict(DEFAULT_BEHAVIOR)
    if isinstance(behavior, Mapping):
        result.update(behavior)
    return result


def _reward_config(config: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        return {}
    value = config.get("behavior_reward", {})
    return value if isinstance(value, Mapping) else {}


def _copy_reward(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple):
        return tuple(value)
    if isinstance(value, dict):
        return copy.deepcopy(value)
    return copy.copy(value)


def _to_loggable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return float(value)
    return value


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
