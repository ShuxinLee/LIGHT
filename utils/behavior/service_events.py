"""Read-only, interval-resolved stop-line crossings for H20 measurement pilots."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def classify_transition(old_lane: str, new_lane: str | None,
                        destinations: set[str], teleported: bool) -> str:
    if teleported:
        return "teleport_excluded"
    if new_lane is None:
        return "disappeared_censored"
    if old_lane == new_lane:
        return "stayed"
    return "crossing" if new_lane in destinations else "lane_change_or_unknown"


class ServiceEventCollector:
    """Logs only confirmed incoming-to-connected-lane transitions, never routes."""
    def __init__(self, world: Any, directory: Path) -> None:
        self.world = world
        self.stream = (directory / "crossings.jsonl").open("x", encoding="utf-8")
        self.links: dict[str, dict[str, Any]] = {}
        for inter in world.intersections:
            for index, group in enumerate(world.eng.trafficlight.getControlledLinks(inter.id)):
                for incoming, outgoing, via in group:
                    item = self.links.setdefault(incoming, {"intersection": inter.id,
                        "destinations": set(), "signals": {}})
                    for lane in (outgoing, via):
                        if lane:
                            item["destinations"].add(lane)
                            item["signals"].setdefault(lane, set()).add(index)
        self.previous: dict[str, dict[str, Any]] = {}
        self.last_crossing: dict[str, tuple[float, str]] = {}
        self.counts: dict[str, int] = {}
        self.steps = 0

    def before_step(self) -> None:
        eng = self.world.eng
        self.previous = {}
        self.before_time = float(eng.simulation.getTime())
        for lane, link in self.links.items():
            ids = list(eng.lane.getLastStepVehicleIDs(lane))
            ids.sort(key=lambda v: eng.vehicle.getLanePosition(v), reverse=True)
            state = eng.trafficlight.getRedYellowGreenState(link["intersection"])
            length = float(eng.lane.getLength(lane))
            for rank, vehicle in enumerate(ids[:10]):
                self.previous[vehicle] = {
                    "vehicle": vehicle, "incoming_lane": lane, "rank": rank,
                    "intersection": link["intersection"], "signal_before": state,
                    "distance_before": length - float(eng.vehicle.getLanePosition(vehicle)),
                    "speed_before": float(eng.vehicle.getSpeed(vehicle)),
                    "type_oracle": str(eng.vehicle.getTypeID(vehicle)),
                    "lane_count_before": len(ids),
                    "queue_before": int(eng.lane.getLastStepHaltingNumber(lane)),
                }

    def after_step(self) -> None:
        eng = self.world.eng
        end = float(eng.simulation.getTime())
        alive = set(eng.vehicle.getIDList())
        teleports = set(eng.simulation.getStartingTeleportIDList())
        self.steps += 1
        for vehicle, old in self.previous.items():
            lane = old["incoming_lane"]
            link = self.links[lane]
            new = str(eng.vehicle.getLaneID(vehicle)) if vehicle in alive else None
            category = classify_transition(lane, new, link["destinations"], vehicle in teleports)
            self.counts[category] = self.counts.get(category, 0) + 1
            if category != "crossing":
                if category != "stayed":
                    self.last_crossing.pop(lane, None)
                continue
            after = eng.trafficlight.getRedYellowGreenState(link["intersection"])
            indices = link["signals"][new]
            green = any(old["signal_before"][i] in "Gg" and after[i] in "Gg" for i in indices)
            previous = self.last_crossing.get(lane)
            row = {**old, "destination_lane": new, "interval_start": self.before_time,
                   "interval_end": end, "signal_after": after,
                   "green_throughout_sample": green,
                   "source": "ORACLE_SYNTHETIC_TYPE_MEASUREMENT_PILOT",
                   "headway_seconds_pilot": end - previous[0] if previous and previous[1] == after and green else None,
                   "headway_status": "DESCRIPTIVE_ONLY_NOT_SATURATION_LABEL"}
            self.stream.write(json.dumps(row, allow_nan=False) + "\n")
            self.last_crossing[lane] = (end, after)
        # A phase interruption invalidates the next within-green headway.
        for lane in list(self.last_crossing):
            state = eng.trafficlight.getRedYellowGreenState(self.links[lane]["intersection"])
            if state != self.last_crossing[lane][1]:
                del self.last_crossing[lane]

    def close(self) -> None:
        self.stream.close()
