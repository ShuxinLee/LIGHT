"""H23 behavior-dependent required-green-time phase prior."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


WINDOW_METERS = 80.0
STOPPED_SPEED_MPS = 0.1
SERVICE_SECONDS: Dict[str, Dict[str, float]] = {
    "behavior_calm": {"startup": 1.0, "headway": 3.0},
    "behavior_neutral": {"startup": 0.9, "headway": 2.6},
    "behavior_aggressive": {"startup": 0.8, "headway": 2.4},
}


@dataclass(frozen=True)
class LaneDemand:
    lane_id: str
    vehicle_ids: Tuple[str, ...]
    vehicle_types: Tuple[str, ...]
    required_green_seconds: float


@dataclass(frozen=True)
class PhaseDemand:
    required_green_seconds: float
    queue: int
    lanes: Tuple[LaneDemand, ...]


def required_green_seconds(vehicle_types: Sequence[str]) -> float:
    """Estimate lane discharge time from ordered stopped-vehicle types."""
    labels = tuple(str(label) for label in vehicle_types)
    if not labels:
        return 0.0
    unsupported = sorted(set(labels) - set(SERVICE_SECONDS))
    if unsupported:
        raise ValueError(f"unsupported controlled vTypes: {unsupported}")
    return float(
        SERVICE_SECONDS[labels[0]]["startup"]
        + sum(SERVICE_SECONDS[label]["headway"] for label in labels[1:])
    )


def stable_rank_scores(values: Sequence[float]) -> np.ndarray:
    """Return descending Borda scores with lower index as the stable tie break."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.all(np.isfinite(array)):
        raise ValueError("rank input must be one finite nonempty vector")
    order = sorted(range(len(array)), key=lambda index: (-array[index], index))
    result = np.empty(len(array), dtype=np.float64)
    for rank, index in enumerate(order):
        result[index] = len(array) - 1 - rank
    return result


def fused_action(logits: Sequence[float], demand: Sequence[float]) -> Tuple[int, int, List[float]]:
    """Return unchanged PPO action and coefficient-free equal-rank fusion action."""
    logits_array = np.asarray(logits, dtype=np.float64)
    demand_array = np.asarray(demand, dtype=np.float64)
    if logits_array.ndim != 1 or logits_array.shape != demand_array.shape:
        raise ValueError("logits and demand must be matching vectors")
    policy_rank = stable_rank_scores(logits_array)
    demand_rank = stable_rank_scores(demand_array)
    combined = policy_rank + demand_rank
    best = float(np.max(combined))
    tied = [index for index, value in enumerate(combined) if value == best]
    candidate = sorted(tied, key=lambda index: (-logits_array[index], index))[0]
    return int(np.argmax(logits_array)), int(candidate), combined.tolist()


def _served_incoming_lanes(world: Any, intersection: Any, phase: Any) -> Tuple[str, ...]:
    links = world.eng.trafficlight.getControlledLinks(intersection.id)
    selected = {
        str(connection[0])
        for index, group in enumerate(links)
        if phase.state[index] in "Gg"
        for connection in group
    }
    if not selected:
        raise ValueError(f"empty served-lane set for {intersection.id}")
    return tuple(sorted(selected))


def _stopped_lane_demand(world: Any, lane_id: str) -> LaneDemand:
    lane_length = float(world.eng.lane.getLength(lane_id))
    eligible: List[Tuple[float, str, str]] = []
    for raw_vehicle_id in world.eng.lane.getLastStepVehicleIDs(lane_id):
        vehicle_id = str(raw_vehicle_id)
        distance = lane_length - float(world.eng.vehicle.getLanePosition(vehicle_id))
        speed = float(world.eng.vehicle.getSpeed(vehicle_id))
        if -1e-6 <= distance <= WINDOW_METERS and speed < STOPPED_SPEED_MPS:
            eligible.append(
                (distance, vehicle_id, str(world.eng.vehicle.getTypeID(vehicle_id)))
            )
    eligible.sort(key=lambda item: (item[0], item[1]))
    vehicle_ids = tuple(item[1] for item in eligible)
    vehicle_types = tuple(item[2] for item in eligible)
    return LaneDemand(
        lane_id=str(lane_id),
        vehicle_ids=vehicle_ids,
        vehicle_types=vehicle_types,
        required_green_seconds=required_green_seconds(vehicle_types),
    )


def phase_demand(world: Any, intersection: Any, phase: Any) -> PhaseDemand:
    lanes = tuple(
        _stopped_lane_demand(world, lane_id)
        for lane_id in _served_incoming_lanes(world, intersection, phase)
    )
    return PhaseDemand(
        required_green_seconds=float(sum(item.required_green_seconds for item in lanes)),
        queue=sum(len(item.vehicle_ids) for item in lanes),
        lanes=lanes,
    )


def intersection_prior(world: Any, intersection: Any) -> Dict[str, Any]:
    demands = [phase_demand(world, intersection, phase) for phase in intersection.green_phases]
    return {
        "prior": [item.required_green_seconds for item in demands],
        "phase_services": [asdict(item) for item in demands],
    }

