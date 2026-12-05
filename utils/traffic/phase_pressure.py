"""Read-only action-specific phase pressure for the frozen H10 protocol."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PhaseTopology:
    """Unique incoming/outgoing lanes controlled by one green-phase action."""

    action_index: int
    links: tuple[tuple[str, str], ...]
    incoming_lanes: tuple[str, ...]
    outgoing_lanes: tuple[str, ...]


def build_phase_topology(intersection: Any) -> tuple[PhaseTopology, ...]:
    """Build a strict one-entry-per-action topology from SUMO controlled links."""

    action_links = tuple(getattr(intersection, "phase_available_lanelinks", ()))
    action_count = len(tuple(getattr(intersection, "phases", ())))
    if action_count <= 0 or len(action_links) != action_count:
        raise ValueError(
            "phase topology must contain exactly one controlled-link entry per action"
        )

    topology: list[PhaseTopology] = []
    for action_index, raw_links in enumerate(action_links):
        links: list[tuple[str, str]] = []
        for raw_link in raw_links:
            if len(raw_link) < 2:
                raise ValueError(f"invalid phase link for action {action_index}: {raw_link}")
            incoming, outgoing = str(raw_link[0]), str(raw_link[1])
            if not incoming or not outgoing:
                raise ValueError(f"empty lane id for action {action_index}")
            links.append((incoming, outgoing))
        if not links:
            raise ValueError(f"action {action_index} has no controlled lane link")
        if len(links) != len(set(links)):
            raise ValueError(f"action {action_index} contains duplicate lane links")
        topology.append(
            PhaseTopology(
                action_index=action_index,
                links=tuple(links),
                incoming_lanes=tuple(sorted({incoming for incoming, _ in links})),
                outgoing_lanes=tuple(sorted({outgoing for _, outgoing in links})),
            )
        )
    if tuple(item.action_index for item in topology) != tuple(range(action_count)):
        raise ValueError("phase action indices are incomplete or duplicated")
    return tuple(topology)


def normalize_phase_pressure(raw_pressure: np.ndarray) -> np.ndarray:
    """Apply the frozen per-intersection max-absolute normalization."""

    raw = np.asarray(raw_pressure, dtype=np.float32).reshape(-1)
    if raw.size == 0 or not bool(np.all(np.isfinite(raw))):
        raise ValueError("phase pressure must be a nonempty finite vector")
    denominator = max(1.0, float(np.max(np.abs(raw))))
    normalized = raw / denominator
    if not bool(np.all(np.isfinite(normalized))):
        raise ValueError("normalized phase pressure must remain finite")
    return normalized.astype(np.float32, copy=False)


class PhasePressureProvider:
    """Compute current phase pressure without mutating simulator or route state."""

    def __init__(
        self,
        world: Any,
        intersection: Any,
        log_interval_queries: int = 30,
    ) -> None:
        self.world = world
        self.intersection = intersection
        self.intersection_id = str(intersection.id)
        self.topology = build_phase_topology(intersection)
        self.log_interval_queries = max(1, int(log_interval_queries))
        self.query_count = 0
        self.finite_query_count = 0
        self.nonconstant_query_count = 0
        self.preferred_phases: set[int] = set()
        self.raw_min = float("inf")
        self.raw_max = float("-inf")
        self.normalized_abs_max = 0.0

    @property
    def action_count(self) -> int:
        return len(self.topology)

    def get_pressure(self) -> np.ndarray:
        lane_counts = self.world.get_info("lane_count")
        raw_values: list[float] = []
        for phase in self.topology:
            try:
                incoming = sum(float(lane_counts[lane]) for lane in phase.incoming_lanes)
                outgoing = sum(float(lane_counts[lane]) for lane in phase.outgoing_lanes)
            except KeyError as exc:
                raise KeyError(
                    f"missing lane count for H10 phase topology at {self.intersection_id}: {exc}"
                ) from exc
            raw_values.append(incoming - outgoing)

        raw = np.asarray(raw_values, dtype=np.float32)
        normalized = normalize_phase_pressure(raw)
        self.query_count += 1
        self.finite_query_count += int(bool(np.all(np.isfinite(normalized))))
        if normalized.size > 1 and float(np.ptp(normalized)) > 1e-8:
            self.nonconstant_query_count += 1
        self.preferred_phases.add(int(np.argmax(normalized)))
        self.raw_min = min(self.raw_min, float(raw.min()))
        self.raw_max = max(self.raw_max, float(raw.max()))
        self.normalized_abs_max = max(
            self.normalized_abs_max, float(np.max(np.abs(normalized)))
        )
        if self.query_count == 1 or self.query_count % self.log_interval_queries == 0:
            print(
                "[PhasePressureH10] "
                + json.dumps(self.snapshot(), sort_keys=True, separators=(",", ":"))
            )
        return normalized

    def topology_snapshot(self) -> dict[str, Any]:
        return {
            "intersection_id": self.intersection_id,
            "action_count": self.action_count,
            "actions": [
                {
                    "action_index": phase.action_index,
                    "links": [list(link) for link in phase.links],
                    "incoming_lanes": list(phase.incoming_lanes),
                    "outgoing_lanes": list(phase.outgoing_lanes),
                }
                for phase in self.topology
            ],
            "topology_valid": True,
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "intersection_id": self.intersection_id,
            "query_count": self.query_count,
            "finite_query_count": self.finite_query_count,
            "nonconstant_query_count": self.nonconstant_query_count,
            "preferred_phases": sorted(self.preferred_phases),
            "raw_min": 0.0 if self.query_count == 0 else self.raw_min,
            "raw_max": 0.0 if self.query_count == 0 else self.raw_max,
            "normalized_abs_max": self.normalized_abs_max,
            "normalization": "per_intersection_max_abs_floor_1",
            "read_only": True,
        }
