"""Agent-independent, read-only metrics for fair TSC comparisons."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping, Sequence


def intersection_metrics(
    incoming_roads: Sequence[Sequence[str]],
    lane_queue: Mapping[str, float],
    lane_delay: Mapping[str, float],
) -> dict[str, float]:
    """Aggregate one intersection without consulting an agent implementation."""
    if not incoming_roads or any(not lanes for lanes in incoming_roads):
        raise ValueError("Incoming roads and lane groups must be nonempty")
    lanes = [lane for road in incoming_roads for lane in road]
    if len(lanes) != len(set(lanes)):
        raise ValueError("Duplicate incoming lane")
    values = [float(source[lane]) for source in (lane_queue, lane_delay) for lane in lanes]
    if not all(isfinite(value) for value in values):
        raise ValueError("Nonfinite metric input")
    queue = sum(float(lane_queue[lane]) for lane in lanes)
    delay = sum(
        sum(float(lane_delay[lane]) for lane in road) / len(road)
        for road in incoming_roads
    ) / len(incoming_roads)
    return {"queue": queue, "delay": delay}


def snapshot(world: object) -> dict[str, dict[str, float]]:
    """Read lane data already subscribed by the simulation world."""
    queue = world.get_info("lane_waiting_count")
    delay = world.get_info("lane_delay")
    return {
        intersection.id: intersection_metrics(
            [intersection.road_lane_mapping[road] for road in intersection.in_roads],
            queue,
            delay,
        )
        for intersection in world.intersections
    }


@dataclass
class CommonMetricAccumulator:
    """Average common metrics over matching decision boundaries and intersections."""

    world: object
    decisions: int = 0
    queue_sum: float = 0.0
    delay_sum: float = 0.0
    intersection_samples: int = 0
    per_intersection: dict[str, dict[str, float]] = field(default_factory=dict)

    def clear(self) -> None:
        self.decisions = 0
        self.queue_sum = 0.0
        self.delay_sum = 0.0
        self.intersection_samples = 0
        self.per_intersection = {}

    def update(self) -> None:
        values = snapshot(self.world)
        self.decisions += 1
        self.intersection_samples += len(values)
        self.queue_sum += sum(item["queue"] for item in values.values())
        self.delay_sum += sum(item["delay"] for item in values.values())
        for intersection_id, item in values.items():
            total = self.per_intersection.setdefault(intersection_id, {"queue": 0.0, "delay": 0.0})
            total["queue"] += item["queue"]
            total["delay"] += item["delay"]

    def result(self) -> dict[str, object]:
        if not self.intersection_samples:
            raise ValueError("No common metric samples")
        return {
            "decisions": self.decisions,
            "intersection_samples": self.intersection_samples,
            "queue": self.queue_sum / self.intersection_samples,
            "delay": self.delay_sum / self.intersection_samples,
            "delay_definition": "dimensionless mean of incoming-road lane means",
            "queue_definition": "sum of incoming stopped vehicles per intersection",
            "per_intersection": {
                key: {name: value / self.decisions for name, value in total.items()}
                for key, total in self.per_intersection.items()
            },
        }
