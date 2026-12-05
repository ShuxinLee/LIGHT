"""H33 causal tick telemetry; no simulator oracle or vehicle mutation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Mapping, Sequence

import numpy as np

from utils.traffic.service_deficit_ppo import (
    GovernorSettings, MovementStatus, QueueVehicle, ServiceClock,
    common_service_features, label_urgency,
)


@dataclass(frozen=True)
class NativeMovement:
    tls: str
    index: int
    incoming: str
    receiver: str
    via: str
    incoming_edge: str
    service: tuple[int, ...]
    protected: tuple[int, ...]

    @property
    def key(self) -> str:
        return f"{self.tls}:{self.index}"


def runtime_layout(engine: Any, intersections: Sequence[Any]) -> tuple[NativeMovement, ...]:
    rows: list[NativeMovement] = []
    if len(intersections) != 16:
        raise ValueError("all16 native intersections required")
    for node in intersections:
        phases = [p.state for p in node.green_phases]
        links = engine.trafficlight.getControlledLinks(node.id)
        if len(phases) != 4 or any(len(p) != len(links) for p in phases):
            raise ValueError("native phase/link mapping mismatch")
        for index, group in enumerate(links):
            if len(group) != 1 or len(group[0]) != 3:
                raise ValueError("ambiguous native movement or missing internal via")
            incoming, receiver, via = group[0]
            service = tuple(a for a, p in enumerate(phases) if p[index] in ("G", "g", "s"))
            protected = tuple(a for a, p in enumerate(phases) if p[index] == "G")
            if not service or not via:
                raise ValueError("unmapped native service/internal connection")
            rows.append(NativeMovement(node.id, index, incoming, receiver, via,
                                       engine.lane.getEdgeID(incoming), service, protected))
    if len({r.key for r in rows}) != len(rows) or len({r.via for r in rows}) != len(rows):
        raise ValueError("ambiguous actual movement/via identity")
    return tuple(rows)


def collect_tick(engine: Any, layout: Sequence[NativeMovement],
                 style_types: Mapping[str, int], intersections: Sequence[Any]) -> dict[str, Any]:
    incoming_edges = {m.incoming_edge for m in layout}
    lanes = sorted({m.incoming for m in layout} | {m.receiver for m in layout})
    vehicles: dict[str, Any] = {}
    for vehicle in engine.vehicle.getIDList():
        lane = engine.vehicle.getLaneID(vehicle)
        edge = engine.vehicle.getRoadID(vehicle)
        first = None
        if edge in incoming_edges:
            visible = engine.vehicle.getNextTLS(vehicle)
            first = list(visible[0]) if visible else None
        kind = engine.vehicle.getTypeID(vehicle)
        vehicles[vehicle] = {"lane": lane, "edge": edge,
                             "speed": float(engine.vehicle.getSpeed(vehicle)),
                             "position": float(engine.vehicle.getLanePosition(vehicle)),
                             "type": kind, "style": style_types.get(kind), "first_tls": first}
    lane_data = {lane: {"ids": list(engine.lane.getLastStepVehicleIDs(lane)),
                        "length": float(engine.lane.getLength(lane)),
                        "speed_limit": float(engine.lane.getMaxSpeed(lane)),
                        "occupancy_percent": float(engine.lane.getLastStepOccupancy(lane))}
                 for lane in lanes}
    return {"time": float(engine.simulation.getTime()), "vehicles": vehicles, "lanes": lane_data,
            "phases": {node.id: {"state": engine.trafficlight.getRedYellowGreenState(node.id),
                                   "green": int(node._strict_green_action),
                                   "yellow_target": node._strict_transition_target,
                                   "phase_age": float(node.current_phase_time)} for node in intersections}}


class CausalTelemetry:
    """Exact current intent and observed boundary crossings, not route continuation."""

    def __init__(self, layout: Sequence[NativeMovement], settings: GovernorSettings,
                 step_seconds: float = .5) -> None:
        if not layout or len({m.key for m in layout}) != len(layout):
            raise ValueError("unique runtime layout required")
        self.layout = tuple(layout)
        self.settings = settings
        if not isfinite(step_seconds) or step_seconds <= 0:
            raise ValueError("explicit actual tick interval required")
        self.step_seconds = step_seconds
        self.by_key = {m.key: m for m in layout}
        self.by_via = {m.via: m for m in layout}
        if len(self.by_via) != len(layout):
            raise ValueError("ambiguous actual internal lane")
        self.incoming_edges = {m.incoming_edge for m in layout}
        self.clock = ServiceClock(tuple(self.by_key))
        self.previous: dict[str, Any] | None = None
        self.observed_stopped: dict[str, float] = {}
        self.intent: dict[str, str] = {}

    def observe(self, tick: dict[str, Any]) -> dict[str, Any]:
        now = tick["time"]
        old = self.previous
        dt = 0.0 if old is None else now - old["time"]
        if not isfinite(now) or now < 0 or (old is not None and dt <= 0):
            raise ValueError("strictly increasing actual clock required")
        if old is not None and abs(dt - self.step_seconds) > 1e-9:
            raise ValueError("CAUSAL_TICK_GAP_NO_STOPPED_DURATION_EXTRAPOLATION")
        vehicles = tick["vehicles"]
        events: list[dict[str, Any]] = []
        discharged = {m.key: 0 for m in self.layout}
        # An observed incoming->via crossing is actual discharge. Disappearance,
        # green, next-TLS changes and movement within the incoming edge are not.
        if old is not None:
            for vehicle, current in vehicles.items():
                prior = old["vehicles"].get(vehicle)
                if prior is None:
                    continue
                actual = self.by_via.get(current["lane"])
                if actual is not None and prior["edge"] == actual.incoming_edge:
                    discharged[actual.key] += 1
                    events.append({"vehicle": vehicle, "movement": actual.key,
                                   "source": "ACTUAL_INCOMING_TO_VIA",
                                   "intent_agreement": self.intent.get(vehicle) == actual.key})
                else:
                    expected = self.by_key.get(self.intent.get(vehicle, ""))
                    if (expected is not None and prior["edge"] == expected.incoming_edge
                            and current["lane"] == expected.receiver):
                        discharged[expected.key] += 1
                        events.append({"vehicle": vehicle, "movement": expected.key,
                                       "source": "OBSERVED_DIRECT_RECEIVER_WITH_PRIOR_INTENT",
                                       "intent_agreement": True})
        intent: dict[str, str] = {}
        unknown: list[str] = []
        for vehicle, current in vehicles.items():
            if not isfinite(current["speed"]) or current["speed"] < 0:
                raise ValueError("current speed missing or invalid")
            elapsed = self.observed_stopped.get(vehicle, 0.0)
            prior = None if old is None else old["vehicles"].get(vehicle)
            if current["speed"] < .1 and prior is not None and prior["speed"] < .1:
                elapsed += dt
            self.observed_stopped[vehicle] = elapsed
            if current["edge"] not in self.incoming_edges:
                continue
            first = current["first_tls"]
            key = f"{first[0]}:{int(first[1])}" if first else ""
            movement = self.by_key.get(key)
            if movement is None or movement.incoming_edge != current["edge"]:
                unknown.append(vehicle)
            else:
                intent[vehicle] = key
        if unknown:
            raise ValueError("CURRENT_INCOMING_INTENT_UNAVAILABLE:" + ",".join(sorted(unknown)))
        queue = {m.key: 0 for m in self.layout}
        by_node: dict[str, list[QueueVehicle]] = {m.tls: [] for m in self.layout}
        oldest = {m.key: 0.0 for m in self.layout}
        for vehicle, key in intent.items():
            current, movement = vehicles[vehicle], self.by_key[key]
            if current["speed"] < .1:
                queue[key] += 1
                oldest[key] = max(oldest[key], self.observed_stopped[vehicle])
                by_node[movement.tls].append(QueueVehicle(vehicle, movement.service,
                    self.observed_stopped[vehicle], current["style"]))
        ages = self.clock.observe(now, queue, discharged)
        statuses: dict[str, list[MovementStatus]] = {m.tls: [] for m in self.layout}
        for movement in self.layout:
            occupancy = tick["lanes"][movement.receiver]["occupancy_percent"]
            if not isfinite(occupancy) or occupancy < 0:
                raise ValueError("current receiver occupancy unavailable")
            statuses[movement.tls].append(MovementStatus(movement.key, movement.service,
                movement.protected, queue[movement.key], ages[movement.key],
                oldest[movement.key], occupancy / 100.0))
        result = {"events": events, "intent": intent, "unknown": unknown,
                  "queue": queue, "discharged": discharged, "service_ages": ages,
                  "observed_stopped_seconds": {v: self.observed_stopped[v] for v in vehicles},
                  "status": statuses, "queued_vehicles": by_node,
                  "common": {k: common_service_features(v, self.settings).reshape(-1).tolist() for k, v in statuses.items()},
                  "behavior": {k: label_urgency(v, self.settings.service_deadline_seconds).reshape(-1).tolist() for k, v in by_node.items()}}
        self.previous = tick
        self.intent = intent
        return result


def incoming_metrics(tick: Mapping[str, Any], roads_by_node: Mapping[str, Sequence[Sequence[str]]]) -> dict[str, Any]:
    nodes = {}
    for node, roads in roads_by_node.items():
        queue = 0
        road_delay = []
        for road in roads:
            lane_delay = []
            for lane in road:
                data = tick["lanes"][lane]
                speeds = [tick["vehicles"][v]["speed"] for v in data["ids"]]
                if not isfinite(data["speed_limit"]) or data["speed_limit"] <= 0:
                    raise ValueError("positive current lane speed limit required")
                queue += sum(speed < .1 for speed in speeds)
                lane_delay.append(1 - float(np.mean(speeds)) / data["speed_limit"] if speeds else 0.)
            road_delay.append(float(np.mean(lane_delay)))
        nodes[node] = {"queue": queue, "delay": float(np.mean(road_delay))}
    return {"nodes": nodes, "queue": float(np.mean([n["queue"] for n in nodes.values()])),
            "delay": float(np.mean([n["delay"] for n in nodes.values()]))}
