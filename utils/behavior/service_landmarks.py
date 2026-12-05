"""Prospective front-vehicle service risk sets, including censored intervals."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from utils.behavior.service_events import ServiceEventCollector, classify_transition


class ServiceLandmarkCollector(ServiceEventCollector):
    def __init__(self, world: Any, directory: Path) -> None:
        super().__init__(world, directory)
        self.risks = (directory / "service_risk_sets.jsonl").open("x", encoding="utf-8")
        self.pending: dict[str, dict[str, Any]] = {}
        self.risk_counts: dict[str, int] = {}

    def before_step(self) -> None:
        super().before_step()
        if abs(self.before_time % 10.0) > 1e-8:
            return
        for vehicle, row in self.previous.items():
            if row["rank"] != 0 or vehicle in self.pending:
                continue
            lane = row["incoming_lane"]
            indices = set().union(*self.links[lane]["signals"].values())
            # Mixed green/red lanes need movement inference, which is not an input here.
            if not all(row["signal_before"][i] in "Gg" for i in indices):
                continue
            self.pending[vehicle] = {**row, "start": self.before_time, "at_risk_steps": 0,
                "feature_source": "ORACLE_SYNTHETIC_TYPE", "target": "residual_front_crossing"}

    def finish(self, vehicle: str, event: bool, reason: str) -> None:
        row = self.pending.pop(vehicle)
        row.update(event=event, termination=reason)
        self.risks.write(json.dumps(row, allow_nan=False) + "\n")
        self.risk_counts[reason] = self.risk_counts.get(reason, 0) + 1

    def after_step(self) -> None:
        super().after_step()
        eng = self.world.eng
        now = float(eng.simulation.getTime())
        alive = set(eng.vehicle.getIDList())
        teleport = set(eng.simulation.getStartingTeleportIDList())
        collisions = set(eng.simulation.getCollidingVehiclesIDList())
        for vehicle, row in list(self.pending.items()):
            lane = row["incoming_lane"]
            state = eng.trafficlight.getRedYellowGreenState(row["intersection"])
            if vehicle in teleport or vehicle in collisions:
                self.finish(vehicle, False, "physical_event_censor")
                continue
            if state != row["signal_before"]:
                self.finish(vehicle, False, "phase_change_censor")
                continue
            new = str(eng.vehicle.getLaneID(vehicle)) if vehicle in alive else None
            kind = classify_transition(lane, new, self.links[lane]["destinations"], False)
            if kind not in ("stayed", "crossing"):
                self.finish(vehicle, False, kind)
                continue
            row["at_risk_steps"] += 1
            if kind == "crossing":
                self.finish(vehicle, True, "crossing")
            elif now - row["start"] >= 10.0:
                self.finish(vehicle, False, "horizon_censor")

    def close(self) -> None:
        for vehicle in list(self.pending):
            self.finish(vehicle, False, "end_of_trajectory_censor")
        self.risks.close()
        super().close()
