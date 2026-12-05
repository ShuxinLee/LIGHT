"""Stronger traffic controls and past-only motion summaries for H20 v2."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from utils.behavior.service_landmarks import ServiceLandmarkCollector


class RichServiceLandmarkCollector(ServiceLandmarkCollector):
    def __init__(self, world: Any, directory: Path) -> None:
        super().__init__(world, directory)
        self.history: dict[str, deque] = {}

    def before_step(self) -> None:
        super().before_step()
        eng = self.world.eng
        alive = set(eng.vehicle.getIDList())
        for vehicle in list(self.history):
            if vehicle not in alive:
                del self.history[vehicle]
        # Current and earlier measurements only; no type/route calls in history.
        for vehicle in alive:
            history = self.history.setdefault(vehicle, deque())
            history.append((self.before_time, float(eng.vehicle.getAcceleration(vehicle))))
            while history and history[0][0] < self.before_time - 30.:
                history.popleft()
        for vehicle, row in self.pending.items():
            if row["start"] != self.before_time or "rich_features" in row:
                continue
            lane = row["incoming_lane"]
            leader = eng.vehicle.getLeader(vehicle, 100.)
            destinations = [d for d in self.links[lane]["destinations"] if not d.startswith(":")]
            accelerations = [a for _, a in self.history[vehicle]]
            row["rich_features"] = [row["distance_before"], row["speed_before"],
                row["lane_count_before"], row["queue_before"], float(eng.vehicle.getAcceleration(vehicle)),
                float(leader[1]) if leader else 100., float(bool(leader)),
                float(eng.lane.getMaxSpeed(lane)),
                mean(float(eng.lane.getLastStepVehicleNumber(d)) for d in destinations),
                mean(float(eng.lane.getLastStepOccupancy(d)) for d in destinations)]
            row["history_features"] = [mean(accelerations), pstdev(accelerations),
                                        sum(a < -.5 for a in accelerations) / len(accelerations)]
            row["history_span"] = self.before_time - self.history[vehicle][0][0]
            row["history_source"] = "PAST_TRAJECTORY_NOT_CALIBRATED_DRIVING_STYLE"
