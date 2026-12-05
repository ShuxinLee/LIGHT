"""Read-only SUMO adapter for prospective startup observation."""
from __future__ import annotations
from collections import deque
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any
from utils.behavior.service_events import ServiceEventCollector
from utils.behavior.startup_events import StartupTracker


class StartupCollector(ServiceEventCollector):
    def __init__(self, world: Any, directory: Path) -> None:
        super().__init__(world, directory)
        self.tracker = StartupTracker(10.)
        self.output = (directory / "startup_events.jsonl").open("x", encoding="utf-8")
        self.history: dict[str, deque] = {}
        self.actions = {inter.id: {p.state: i for i, p in enumerate(inter.green_phases)}
                        for inter in world.intersections}
        self.last_time = 0.
        self.startup_counts: dict[str, int] = {}

    def snapshot(self, features: bool) -> dict:
        eng = self.world.eng
        fronts = {r["incoming_lane"]: r for r in self.previous.values() if r["rank"] == 0} if features else {}
        result = {}
        for lane, link in self.links.items():
            state = eng.trafficlight.getRedYellowGreenState(link["intersection"])
            indices = set().union(*link["signals"].values())
            green = all(state[i] in "Gg" for i in indices)
            action = self.actions[link["intersection"]].get(state)
            if green and action is None:
                raise ValueError("unmapped executed green action")
            row = fronts.get(lane)
            vector = None
            if row:
                vehicle = row["vehicle"]
                acceleration = float(eng.vehicle.getAcceleration(vehicle))
                history = self.history.setdefault(vehicle, deque())
                history.append((self.before_time, acceleration))
                while history[0][0] < self.before_time - 30:
                    history.popleft()
                values = [a for _, a in history]
                vector = {"distance": row["distance_before"], "speed": row["speed_before"],
                    "lane_count": row["lane_count_before"], "queue": row["queue_before"],
                    "acceleration": acceleration, "history_accel_mean": mean(values),
                    "history_accel_std": pstdev(values), "history_samples": len(values),
                    "history_span": self.before_time - history[0][0], "oracle_type": row["type_oracle"],
                    "history_scope": "front-vehicle observations only; gaps not interpolated",
                    "oracle_scope": "SYNTHETIC_NOT_CALIBRATED"}
            result[lane] = {"green": green, "state": state, "action_id": action,
                "intersection_id": link["intersection"], "destinations": link["destinations"],
                "front": row["vehicle"] if row else None,
                "queued": row["speed_before"] < .1 if row else None, "features": vector}
        return result

    def before_step(self) -> None:
        super().before_step()
        alive = set(self.world.eng.vehicle.getIDList())
        for vehicle in list(self.history):
            if vehicle not in alive:
                del self.history[vehicle]
        self.before_snapshot = self.snapshot(True)

    def emit(self, rows: list[dict]) -> None:
        for row in rows:
            self.output.write(json.dumps(row, allow_nan=False) + "\n")
            reason = row["termination"]
            self.startup_counts[reason] = self.startup_counts.get(reason, 0) + 1

    def after_step(self) -> None:
        super().after_step()
        eng = self.world.eng
        self.last_time = float(eng.simulation.getTime())
        vehicles = {str(v): str(eng.vehicle.getLaneID(v)) for v in eng.vehicle.getIDList()}
        excluded = set(eng.simulation.getStartingTeleportIDList()) | set(eng.simulation.getCollidingVehiclesIDList())
        self.emit(self.tracker.observe(self.before_time, self.last_time, self.before_snapshot,
                                      self.snapshot(False), vehicles, excluded))

    def close(self) -> None:
        self.emit(self.tracker.close(self.last_time))
        self.output.close()
        super().close()
