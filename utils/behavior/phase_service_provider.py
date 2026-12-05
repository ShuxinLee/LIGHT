"""Read-only action-level traffic and driving-behavior service features for H19."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Mapping

import numpy as np

from utils.traffic.phase_pressure import build_phase_topology
from .phase_vtype_provider import DEFAULT_TYPE_MAP, LABELS


class PhaseServiceProvider:
    """Build current-step phase features without changing simulator state."""

    feature_dim = 7

    def __init__(
        self,
        world: Any,
        intersection: Any,
        *,
        mode: str,
        count_scale: float = 20.0,
        type_map: Mapping[str, str] | None = None,
    ) -> None:
        if mode not in {"traffic_only", "aligned", "shuffled"}:
            raise ValueError(f"unsupported H19 provider mode: {mode}")
        self.world = world
        self.intersection = intersection
        self.topology = build_phase_topology(intersection)
        self.mode = mode
        self.count_scale = float(count_scale)
        if not np.isfinite(self.count_scale) or self.count_scale <= 0:
            raise ValueError("H19 count_scale must be finite and positive")
        self.type_map = dict(type_map or DEFAULT_TYPE_MAP)
        self.query_count = 0
        self.observed_query_count = 0
        self.nonconstant_query_count = 0
        self.shuffled_changed_query_count = 0
        self.type_counts: Counter[str] = Counter()

    def get_features(self) -> np.ndarray:
        rows: list[list[float]] = []
        for phase in self.topology:
            vehicle_ids: list[str] = []
            stopped = 0.0
            for lane_id in phase.incoming_lanes:
                vehicle_ids.extend(self.world.eng.lane.getLastStepVehicleIDs(lane_id))
                stopped += float(self.world.eng.lane.getLastStepHaltingNumber(lane_id))
            vehicle_ids = list(dict.fromkeys(str(item) for item in vehicle_ids))
            counts: Counter[str] = Counter()
            for vehicle_id in vehicle_ids:
                type_id = str(self.world.eng.vehicle.getTypeID(vehicle_id))
                label = self.type_map.get(type_id)
                if label not in LABELS:
                    raise ValueError(f"unknown H19 vehicle type: {type_id}")
                counts[str(label)] += 1
            self.type_counts.update(counts)
            total = len(vehicle_ids)
            shares = [counts[label] / total if total else 0.0 for label in LABELS]
            entropy = (
                -sum(value * math.log(value + 1e-12) for value in shares) / math.log(3.0)
                if total else 0.0
            )
            entropy = min(1.0, max(0.0, entropy))
            rows.append([
                min(1.0, total / self.count_scale),
                min(1.0, stopped / self.count_scale),
                *shares,
                entropy,
                1.0 if total else 0.0,
            ])

        aligned = np.asarray(rows, dtype=np.float32)
        if self.mode == "traffic_only":
            result = aligned.copy()
            result[:, 2:6] = 0.0
        elif self.mode == "shuffled" and len(rows) > 1:
            result = aligned.copy()
            result[:, 2:6] = np.roll(aligned[:, 2:6], shift=1, axis=0)
            self.shuffled_changed_query_count += int(
                not np.array_equal(result[:, 2:6], aligned[:, 2:6])
            )
        else:
            result = aligned

        if result.shape != (len(self.topology), self.feature_dim):
            raise ValueError("invalid H19 phase-service shape")
        if not bool(np.isfinite(result).all()):
            raise ValueError("nonfinite H19 phase-service feature")
        observed = result[:, 6] > 0
        if self.mode != "traffic_only" and bool(observed.any()):
            sums = result[observed, 2:5].sum(axis=1)
            if not bool(np.allclose(sums, 1.0, atol=1e-6)):
                raise ValueError("H19 behavior proportions do not sum to one")
        self.query_count += 1
        self.observed_query_count += int(bool(observed.any()))
        self.nonconstant_query_count += int(
            result.shape[0] > 1 and float(np.max(np.ptp(result, axis=0))) > 1e-8
        )
        return result

    def snapshot(self) -> dict[str, Any]:
        return {
            "source": "ONLINE_CURRENT_PHASE_SERVICE",
            "mode": self.mode,
            "query_count": self.query_count,
            "observed_query_count": self.observed_query_count,
            "nonconstant_query_count": self.nonconstant_query_count,
            "shuffled_changed_query_count": self.shuffled_changed_query_count,
            "type_counts": dict(sorted(self.type_counts.items())),
            "read_only": True,
            "current_step_only": True,
        }
