"""Read current local SUMO vehicle types as a controlled behavior-state source.

This provider is intentionally read-only.  It observes the vehicles currently
present on an intersection's incoming lanes and maps their frozen SUMO vType
identifiers to calm, neutral, or aggressive labels.  It never reads future
departures, routes, rewards, returns, or evaluation metrics, and it never calls
any mutating TraCI/libsumo API.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import threading
from typing import Any, Dict, Mapping


DEFAULT_TYPE_MAP = {
    "behavior_calm": "calm",
    "behavior_neutral": "neutral",
    "behavior_aggressive": "aggressive",
}
_LABELS = ("calm", "neutral", "aggressive")


class OnlineVTypeBehaviorProvider:
    """Provide current-step behavior composition from incoming-lane vTypes."""

    def __init__(
        self,
        world: Any,
        type_map: Mapping[str, str] | None = None,
        *,
        strict_unknown_types: bool = True,
        log_interval_queries: int = 0,
    ) -> None:
        self.world = world
        raw_map = dict(type_map or DEFAULT_TYPE_MAP)
        self.type_map = {str(key): str(value).strip().lower() for key, value in raw_map.items()}
        invalid = sorted(set(self.type_map.values()) - set(_LABELS))
        if invalid:
            raise ValueError(f"unsupported H9 behavior labels: {invalid}")
        self.strict_unknown_types = bool(strict_unknown_types)
        self.log_interval_queries = max(0, int(log_interval_queries))
        self._lock = threading.Lock()
        self._query_count = 0
        self._nonfallback_query_count = 0
        self._reconciliation_checks = 0
        self._reconciliation_failures = 0
        self._queried_intersections: set[str] = set()
        self._observed_intersections: set[str] = set()
        self._type_counts: Counter[str] = Counter()
        self._unknown_type_counts: Counter[str] = Counter()
        self._composition_keys: set[tuple[float, float, float]] = set()
        self._intersection_compositions: dict[str, set[tuple[float, float, float]]] = defaultdict(set)
        self._time_compositions: dict[str, set[tuple[float, float, float]]] = defaultdict(set)
        self._composition_min = [1.0, 1.0, 1.0]
        self._composition_max = [0.0, 0.0, 0.0]

    def _incoming_lanes(self, intersection_id: str) -> list[str]:
        intersection = self.world.id2intersection[str(intersection_id)]
        lanes: list[str] = []
        for road_id in intersection.in_roads:
            lanes.extend(intersection.road_lane_mapping.get(road_id, []))
        return list(dict.fromkeys(str(lane_id) for lane_id in lanes))

    def _current_vehicle_ids(self, intersection_id: str) -> list[str]:
        vehicle_ids: list[str] = []
        for lane_id in self._incoming_lanes(intersection_id):
            vehicle_ids.extend(self.world.eng.lane.getLastStepVehicleIDs(lane_id))
        return list(dict.fromkeys(str(vehicle_id) for vehicle_id in vehicle_ids))

    @staticmethod
    def _fallback(intersection_id: str, sim_time: Any, unknown_count: int = 0) -> Dict[str, Any]:
        return {
            "calm_share": 1.0 / 3.0,
            "neutral_share": 1.0 / 3.0,
            "aggressive_share": 1.0 / 3.0,
            "behavior_entropy": math.log(3.0),
            "dominant_style": "neutral",
            "total_trip_count": 0,
            "trip_count": 0,
            "is_default": True,
            "valid": False,
            "intersection_id": str(intersection_id),
            "time_bin": str(sim_time),
            "source": "ONLINE_CURRENT_VTYPE",
            "unknown_type_count": int(unknown_count),
        }

    def get_behavior(self, intersection_id: str, sim_time: Any) -> Dict[str, Any]:
        intersection_id = str(intersection_id)
        vehicle_ids = self._current_vehicle_ids(intersection_id)
        counts: Counter[str] = Counter()
        unknown: Counter[str] = Counter()
        for vehicle_id in vehicle_ids:
            type_id = str(self.world.eng.vehicle.getTypeID(vehicle_id))
            label = self.type_map.get(type_id)
            if label is None:
                unknown[type_id] += 1
            else:
                counts[label] += 1

        with self._lock:
            self._query_count += 1
            self._reconciliation_checks += 1
            if sum(counts.values()) + sum(unknown.values()) != len(vehicle_ids):
                self._reconciliation_failures += 1
            self._queried_intersections.add(intersection_id)
            self._type_counts.update(counts)
            self._unknown_type_counts.update(unknown)

        if unknown and self.strict_unknown_types:
            raise ValueError(f"unknown H9 vTypes at {intersection_id}: {dict(unknown)}")

        total = sum(counts.values())
        if total <= 0:
            result = self._fallback(intersection_id, sim_time, sum(unknown.values()))
        else:
            shares = [counts[label] / total for label in _LABELS]
            entropy = -sum(value * math.log(value + 1e-12) for value in shares)
            dominant = _LABELS[max(range(len(shares)), key=shares.__getitem__)]
            result = {
                "calm_share": shares[0],
                "neutral_share": shares[1],
                "aggressive_share": shares[2],
                "behavior_entropy": entropy,
                "dominant_style": dominant,
                "total_trip_count": total,
                "trip_count": total,
                "is_default": False,
                "valid": True,
                "intersection_id": intersection_id,
                "time_bin": str(sim_time),
                "source": "ONLINE_CURRENT_VTYPE",
                "unknown_type_count": sum(unknown.values()),
            }
            key = tuple(round(value, 6) for value in shares)
            time_key = str(sim_time)
            with self._lock:
                self._nonfallback_query_count += 1
                self._observed_intersections.add(intersection_id)
                self._composition_keys.add(key)
                self._intersection_compositions[intersection_id].add(key)
                self._time_compositions[time_key].add(key)
                for index, value in enumerate(shares):
                    self._composition_min[index] = min(self._composition_min[index], value)
                    self._composition_max[index] = max(self._composition_max[index], value)

        if self.log_interval_queries and self._query_count % self.log_interval_queries == 0:
            print("[H9OnlineVTypeCoverage] " + json.dumps(self.snapshot(), sort_keys=True))
        return result

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            query_count = self._query_count
            nonfallback = self._nonfallback_query_count
            temporal_variation = any(
                len(values) > 1 for values in self._intersection_compositions.values()
            )
            spatial_variation = any(len(values) > 1 for values in self._time_compositions.values())
            return {
                "source": "ONLINE_CURRENT_VTYPE",
                "query_count": query_count,
                "nonfallback_query_count": nonfallback,
                "nonfallback_fraction": nonfallback / query_count if query_count else 0.0,
                "reconciliation_checks": self._reconciliation_checks,
                "reconciliation_failures": self._reconciliation_failures,
                "all_queries_reconciled": (
                    self._reconciliation_checks == query_count
                    and self._reconciliation_failures == 0
                ),
                "queried_intersection_count": len(self._queried_intersections),
                "observed_intersection_count": len(self._observed_intersections),
                "observed_intersections": sorted(self._observed_intersections),
                "type_counts": dict(sorted(self._type_counts.items())),
                "unknown_type_counts": dict(sorted(self._unknown_type_counts.items())),
                "all_three_labels_observed": all(self._type_counts[label] > 0 for label in _LABELS),
                "unique_composition_count": len(self._composition_keys),
                "temporal_variation": temporal_variation,
                "spatial_variation": spatial_variation,
                "composition_min": dict(zip(_LABELS, self._composition_min)),
                "composition_max": dict(zip(_LABELS, self._composition_max)),
                "strict_unknown_types": self.strict_unknown_types,
            }
