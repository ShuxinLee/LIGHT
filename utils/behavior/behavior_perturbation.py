"""Deterministic behavior-state perturbations for placebo ablations.

Perturbations affect only behavior features. They do not change traffic state,
reward, action space, route guidance, rerouting, or assignment.
"""

from __future__ import annotations

import hashlib
import math
from datetime import timedelta
from typing import Any, Dict, Mapping

import pandas as pd


def _enabled(config: Mapping[str, Any]) -> bool:
    value = config.get("enabled", False)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _stable_index(key: str, size: int, seed: int) -> int:
    if size <= 0:
        return 0
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % size


def _with_meta(behavior: Dict[str, Any], **meta: Any) -> Dict[str, Any]:
    result = dict(behavior)
    result.update(meta)
    return result


def get_behavior_with_perturbation(
    behavior_provider: Any,
    intersection_id: str,
    sim_time: Any,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return behavior with deterministic placebo perturbation if enabled."""
    perturb_cfg = config.get("behavior_perturbation", {}) if isinstance(config, Mapping) else {}
    base = behavior_provider.get_behavior(intersection_id, sim_time)
    if not isinstance(perturb_cfg, Mapping) or not _enabled(perturb_cfg):
        return _with_meta(base, perturbation_mode="none", is_perturbed=False)

    mode = str(perturb_cfg.get("mode", "none"))
    seed = int(perturb_cfg.get("seed", 42) or 42)
    if mode == "none":
        return _with_meta(base, perturbation_mode=mode, is_perturbed=False)
    if mode == "confidence_zero":
        result = dict(base)
        result["behavior_entropy"] = math.log(3.0)
        result["confidence_override"] = 0.0
        return _with_meta(result, perturbation_mode=mode, is_perturbed=True)
    if mode == "time_shift_behavior":
        shift_bins = int(perturb_cfg.get("shift_bins", 1) or 1)
        minutes = int(getattr(behavior_provider, "time_bin_minutes", 15) or 15)
        shifted_time = pd.Timestamp(behavior_provider._align_time_bin(sim_time)) + pd.Timedelta(
            minutes=shift_bins * minutes
        )
        shifted = behavior_provider.get_behavior(intersection_id, shifted_time)
        return _with_meta(
            shifted,
            perturbation_mode=mode,
            is_perturbed=True,
            original_time_bin=base.get("time_bin", ""),
            used_time_bin=str(shifted_time),
            original_intersection=intersection_id,
            used_intersection=intersection_id,
            original_grid=base.get("mapped_grid_id", ""),
            used_grid=shifted.get("mapped_grid_id", ""),
        )
    if mode == "space_shuffle_behavior":
        ids = sorted(getattr(behavior_provider.mapping, "mapping", {}).keys())
        if not ids:
            return _with_meta(base, perturbation_mode=mode, is_perturbed=False)
        index = _stable_index(intersection_id, len(ids), seed)
        used_intersection = ids[index]
        if used_intersection == intersection_id and len(ids) > 1:
            used_intersection = ids[(index + 1) % len(ids)]
        shuffled = behavior_provider.get_behavior(used_intersection, sim_time)
        return _with_meta(
            shuffled,
            perturbation_mode=mode,
            is_perturbed=used_intersection != intersection_id,
            original_intersection=intersection_id,
            used_intersection=used_intersection,
            original_time_bin=base.get("time_bin", ""),
            used_time_bin=shuffled.get("time_bin", ""),
            original_grid=base.get("mapped_grid_id", ""),
            used_grid=shuffled.get("mapped_grid_id", ""),
        )
    if mode == "random_behavior":
        keys = sorted(getattr(behavior_provider, "_index", {}).keys(), key=lambda item: tuple(map(str, item)))
        if not keys:
            return _with_meta(base, perturbation_mode=mode, is_perturbed=False)
        index = _stable_index(f"{intersection_id}:{sim_time}", len(keys), seed)
        key = keys[index]
        sampled = dict(behavior_provider._index[key])
        return _with_meta(
            sampled,
            perturbation_mode=mode,
            is_perturbed=True,
            original_intersection=intersection_id,
            used_intersection="",
            original_time_bin=base.get("time_bin", ""),
            used_time_bin=str(key[2]),
            original_grid=base.get("mapped_grid_id", ""),
            used_grid=f"{key[0]},{key[1]}",
        )
    return _with_meta(base, perturbation_mode=mode, is_perturbed=False)
