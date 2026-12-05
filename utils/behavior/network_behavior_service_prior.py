"""Frozen B28 behavior-adjusted service-pressure prior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


WINDOW_METERS = 80.0
MAX_SPEED_MPS = 2.0
DEPTH_PER_LANE = 3
LOGIT_COEFFICIENT = 0.25
STOPPED_SPEED_MPS = 0.1
PROFILE = {
    "behavior_calm": {"accel": 1.8, "tau": 1.4},
    "behavior_neutral": {"accel": 2.4, "tau": 1.0},
    "behavior_aggressive": {"accel": 3.0, "tau": 0.8},
}
NEUTRAL_SERVICE = np.sqrt(PROFILE["behavior_neutral"]["accel"] / 2.4) / PROFILE[
    "behavior_neutral"
]["tau"]


@dataclass(frozen=True)
class PhaseService:
    pressure: float
    queue: int
    downstream_count: int
    service_index: float
    selected_vehicle_ids: Tuple[str, ...]
    selected_type_counts: Dict[str, int]


def standardized_behavior_prior(
    pressure: Sequence[float], service_index: Sequence[float]
) -> np.ndarray:
    pressure_array = np.asarray(pressure, dtype=np.float64)
    service_array = np.asarray(service_index, dtype=np.float64)
    if pressure_array.shape != service_array.shape or pressure_array.ndim != 1:
        raise ValueError("pressure and service_index must be matching vectors")
    raw = pressure_array * (service_array - 1.0)
    if not np.all(np.isfinite(raw)):
        raise ValueError("nonfinite behavior-service prior")
    standard_deviation = float(np.std(raw))
    if standard_deviation <= 1e-12:
        return np.zeros_like(raw)
    return (raw - float(np.mean(raw))) / standard_deviation


def _served_lanes(world: Any, intersection: Any, phase: Any) -> Tuple[set[str], set[str]]:
    links = world.eng.trafficlight.getControlledLinks(intersection.id)
    selected = [
        connection
        for index, group in enumerate(links)
        if phase.state[index] in "Gg"
        for connection in group
    ]
    incoming = {str(connection[0]) for connection in selected}
    outgoing = {str(connection[1]) for connection in selected}
    if not incoming:
        raise ValueError(f"empty served-lane set for {intersection.id}")
    return incoming, outgoing


def _lane_selected_vehicles(world: Any, lane: str) -> List[str]:
    lane_length = float(world.eng.lane.getLength(lane))
    eligible: List[Tuple[float, str]] = []
    for vehicle_id in world.eng.lane.getLastStepVehicleIDs(lane):
        distance = lane_length - float(world.eng.vehicle.getLanePosition(vehicle_id))
        speed = float(world.eng.vehicle.getSpeed(vehicle_id))
        if -1e-6 <= distance <= WINDOW_METERS and speed <= MAX_SPEED_MPS:
            eligible.append((distance, str(vehicle_id)))
    eligible.sort()
    return [vehicle_id for _, vehicle_id in eligible[:DEPTH_PER_LANE]]


def phase_service(world: Any, intersection: Any, phase: Any) -> PhaseService:
    incoming, outgoing = _served_lanes(world, intersection, phase)
    incoming_ids = {
        str(vehicle_id)
        for lane in incoming
        for vehicle_id in world.eng.lane.getLastStepVehicleIDs(lane)
    }
    outgoing_ids = {
        str(vehicle_id)
        for lane in outgoing
        for vehicle_id in world.eng.lane.getLastStepVehicleIDs(lane)
    }
    queue = sum(
        float(world.eng.vehicle.getSpeed(vehicle_id)) < STOPPED_SPEED_MPS
        for vehicle_id in incoming_ids
    )
    downstream_count = len(outgoing_ids)
    pressure = float(max(queue - downstream_count, 0))

    selected = tuple(
        vehicle_id
        for lane in sorted(incoming)
        for vehicle_id in _lane_selected_vehicles(world, lane)
    )
    type_counts = {label: 0 for label in PROFILE}
    services: List[float] = []
    for vehicle_id in selected:
        label = str(world.eng.vehicle.getTypeID(vehicle_id))
        if label not in PROFILE:
            raise ValueError(f"unsupported controlled vType {label!r} for {vehicle_id}")
        type_counts[label] += 1
        profile = PROFILE[label]
        services.append(
            float(np.sqrt(profile["accel"] / 2.4) / profile["tau"] / NEUTRAL_SERVICE)
        )
    service_index = float(np.mean(services)) if services else 0.0
    return PhaseService(
        pressure=pressure,
        queue=int(queue),
        downstream_count=int(downstream_count),
        service_index=service_index,
        selected_vehicle_ids=selected,
        selected_type_counts=type_counts,
    )


def intersection_prior(world: Any, intersection: Any) -> Dict[str, Any]:
    services = [phase_service(world, intersection, phase) for phase in intersection.green_phases]
    prior = standardized_behavior_prior(
        [item.pressure for item in services],
        [item.service_index for item in services],
    )
    if len(prior) != len(intersection.green_phases):
        raise ValueError("prior/action dimension mismatch")
    return {
        "prior": prior,
        "phase_services": [
            {
                "pressure": item.pressure,
                "queue": item.queue,
                "downstream_count": item.downstream_count,
                "service_index": item.service_index,
                "selected_vehicle_ids": list(item.selected_vehicle_ids),
                "selected_type_counts": item.selected_type_counts,
            }
            for item in services
        ],
    }
