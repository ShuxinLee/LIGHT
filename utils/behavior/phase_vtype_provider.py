"""Read-only action-aligned vehicle-type counts for frozen H17."""

from __future__ import annotations

from collections import Counter
import json
from typing import Any, Mapping

import numpy as np

from utils.traffic.phase_pressure import build_phase_topology


DEFAULT_TYPE_MAP = {
    "behavior_calm": "calm",
    "behavior_neutral": "neutral",
    "behavior_aggressive": "aggressive",
}
LABELS = ("calm", "neutral", "aggressive")


class PhaseVTypeBehaviorProvider:
    """Count current vTypes on the incoming lanes served by each phase."""

    feature_dim = 4

    def __init__(
        self,
        world: Any,
        intersection: Any,
        *,
        type_map: Mapping[str, str] | None = None,
        count_scale: float = 20.0,
        strict_unknown_types: bool = True,
        log_interval_queries: int = 0,
    ) -> None:
        self.world = world
        self.intersection = intersection
        self.intersection_id = str(intersection.id)
        self.topology = build_phase_topology(intersection)
        self.type_map = {
            str(type_id): str(label).strip().lower()
            for type_id, label in dict(type_map or DEFAULT_TYPE_MAP).items()
        }
        invalid = sorted(set(self.type_map.values()) - set(LABELS))
        if invalid:
            raise ValueError(f"unsupported H17 behavior labels: {invalid}")
        self.count_scale = float(count_scale)
        if not np.isfinite(self.count_scale) or self.count_scale <= 0.0:
            raise ValueError("H17 count_scale must be finite and positive")
        self.strict_unknown_types = bool(strict_unknown_types)
        self.log_interval_queries = max(0, int(log_interval_queries))

        self.query_count = 0
        self.reconciliation_checks = 0
        self.reconciliation_failures = 0
        self.nonconstant_action_query_count = 0
        self.observed_query_count = 0
        self.type_counts: Counter[str] = Counter()
        self.unknown_type_counts: Counter[str] = Counter()
        self.observed_actions: set[int] = set()
        self.tensor_signatures: set[tuple[float, ...]] = set()
        self.action_signatures: dict[int, set[tuple[float, ...]]] = {
            phase.action_index: set() for phase in self.topology
        }
        self.raw_count_min = float("inf")
        self.raw_count_max = float("-inf")

    @property
    def action_count(self) -> int:
        return len(self.topology)

    def _vehicle_ids(self, lanes: tuple[str, ...]) -> list[str]:
        vehicle_ids: list[str] = []
        for lane_id in lanes:
            vehicle_ids.extend(self.world.eng.lane.getLastStepVehicleIDs(lane_id))
        return list(dict.fromkeys(str(vehicle_id) for vehicle_id in vehicle_ids))

    def get_phase_behavior(self) -> np.ndarray:
        rows: list[list[float]] = []
        raw_counts: list[int] = []
        query_types: Counter[str] = Counter()
        query_unknown: Counter[str] = Counter()

        for phase in self.topology:
            vehicle_ids = self._vehicle_ids(phase.incoming_lanes)
            counts: Counter[str] = Counter()
            unknown: Counter[str] = Counter()
            for vehicle_id in vehicle_ids:
                type_id = str(self.world.eng.vehicle.getTypeID(vehicle_id))
                label = self.type_map.get(type_id)
                if label is None:
                    unknown[type_id] += 1
                else:
                    counts[label] += 1

            self.reconciliation_checks += 1
            if sum(counts.values()) + sum(unknown.values()) != len(vehicle_ids):
                self.reconciliation_failures += 1
            query_types.update(counts)
            query_unknown.update(unknown)
            if unknown and self.strict_unknown_types:
                self.unknown_type_counts.update(unknown)
                raise ValueError(
                    f"unknown H17 vTypes at {self.intersection_id} "
                    f"phase {phase.action_index}: {dict(unknown)}"
                )

            total = sum(counts.values())
            raw_counts.extend(counts[label] for label in LABELS)
            if total > 0:
                self.observed_actions.add(phase.action_index)
            rows.append(
                [
                    min(1.0, counts[label] / self.count_scale)
                    for label in LABELS
                ]
                + [1.0 if total > 0 else 0.0]
            )

        tensor = np.asarray(rows, dtype=np.float32)
        expected = (self.action_count, self.feature_dim)
        if tensor.shape != expected or not bool(np.all(np.isfinite(tensor))):
            raise ValueError(
                f"invalid H17 phase behavior tensor at {self.intersection_id}: "
                f"expected {expected}, got {tensor.shape}"
            )

        self.query_count += 1
        self.type_counts.update(query_types)
        self.unknown_type_counts.update(query_unknown)
        if bool(np.any(tensor[:, 3] > 0.0)):
            self.observed_query_count += 1
        if self.action_count > 1 and float(np.max(np.ptp(tensor, axis=0))) > 1e-8:
            self.nonconstant_action_query_count += 1
        signature = tuple(round(float(value), 6) for value in tensor.reshape(-1))
        self.tensor_signatures.add(signature)
        for phase in self.topology:
            self.action_signatures[phase.action_index].add(
                tuple(round(float(value), 6) for value in tensor[phase.action_index])
            )
        if raw_counts:
            self.raw_count_min = min(self.raw_count_min, float(min(raw_counts)))
            self.raw_count_max = max(self.raw_count_max, float(max(raw_counts)))

        if self.log_interval_queries and (
            self.query_count == 1
            or self.query_count % self.log_interval_queries == 0
        ):
            print(
                "[PhaseVTypeBehaviorH17] "
                + json.dumps(self.snapshot(), sort_keys=True, separators=(",", ":"))
            )
        return tensor

    def topology_snapshot(self) -> dict[str, Any]:
        return {
            "intersection_id": self.intersection_id,
            "action_count": self.action_count,
            "actions": [
                {
                    "action_index": phase.action_index,
                    "incoming_lanes": list(phase.incoming_lanes),
                    "links": [list(link) for link in phase.links],
                }
                for phase in self.topology
            ],
            "topology_valid": True,
        }

    def snapshot(self) -> dict[str, Any]:
        temporal_variation = any(
            len(signatures) > 1 for signatures in self.action_signatures.values()
        )
        return {
            "source": "ONLINE_CURRENT_PHASE_VTYPE",
            "intersection_id": self.intersection_id,
            "query_count": self.query_count,
            "observed_query_count": self.observed_query_count,
            "observed_fraction": (
                self.observed_query_count / self.query_count if self.query_count else 0.0
            ),
            "reconciliation_checks": self.reconciliation_checks,
            "reconciliation_failures": self.reconciliation_failures,
            "all_queries_reconciled": self.reconciliation_failures == 0,
            "nonconstant_action_query_count": self.nonconstant_action_query_count,
            "observed_actions": sorted(self.observed_actions),
            "type_counts": dict(sorted(self.type_counts.items())),
            "unknown_type_counts": dict(sorted(self.unknown_type_counts.items())),
            "all_three_labels_observed": all(self.type_counts[label] > 0 for label in LABELS),
            "unique_tensor_count": len(self.tensor_signatures),
            "temporal_variation": temporal_variation,
            "raw_count_min": 0.0 if self.query_count == 0 else self.raw_count_min,
            "raw_count_max": 0.0 if self.query_count == 0 else self.raw_count_max,
            "count_scale": self.count_scale,
            "strict_unknown_types": self.strict_unknown_types,
            "read_only": True,
            "current_step_only": True,
        }

