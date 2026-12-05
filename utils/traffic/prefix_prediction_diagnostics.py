"""Read-only physical counts and paired shadow labels; no feedback to control."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from utils.traffic.network_predictive_control_recovery1 import NetworkPlanner
from utils.traffic.prefix_behavior_network_control import PrefixPlanner, PrefixSnapshot, neutralize


class PredictionDiagnostics:
    def __init__(self, live: Any, directory: Path) -> None:
        self.live, self.eng = live, live.world.eng
        self.counts = np.zeros(len(live.topology.lane_ids), dtype=int)
        self.rows: list[dict[str, Any]] = []
        self.pending: dict[str, Any] | None = None
        self.previous: dict[str, int] = {}
        self.exclusions = {"teleport": 0, "unconnected_transition": 0, "disappeared": 0}
        self.halting_max_difference = 0
        self.neutral_limit_error = 0.0
        self.style_mass_error = 0.0
        self.connected: dict[int, set[str]] = {}
        for inter in live.world.intersections:
            for links in self.eng.trafficlight.getControlledLinks(inter.id):
                for source, outgoing, via in links:
                    lane = live.lane_index.get(str(source))
                    if lane is not None:
                        self.connected.setdefault(lane, set()).update((str(outgoing), str(via)))
        self.events = (directory / "crossings.jsonl").open("x", encoding="utf-8")

    def physical_queue(self) -> np.ndarray:
        values = np.zeros(len(self.counts))
        for lane in np.flatnonzero(self.live.topology.owner >= 0):
            name = self.live.topology.lane_ids[lane]
            values[lane] = sum(float(self.eng.vehicle.getSpeed(v)) < self.live.settings.stopped_speed_threshold
                               for v in self.eng.lane.getLastStepVehicleIDs(name))
            halting = int(self.eng.lane.getLastStepHaltingNumber(name))
            self.halting_max_difference = max(self.halting_max_difference, abs(int(values[lane]) - halting))
        return values

    def forecast(self, now: float, state: PrefixSnapshot, action: np.ndarray) -> None:
        if self.pending is not None:
            raise RuntimeError("previous registered forecast interval not closed")
        t, s = self.live.topology, self.live.settings
        plan = np.tile(action, (s.horizon_intervals, 1))
        prefix = PrefixPlanner(t, s).rollout(state, plan)
        neutral_state = neutralize(state)
        neutral = PrefixPlanner(t, s).rollout(neutral_state, plan)
        original = NetworkPlanner(t, s).rollout(neutral_state, plan)
        self.neutral_limit_error = max(self.neutral_limit_error, abs(original.cost - neutral.cost),
            float(np.abs(original.queue - neutral.queue).max()),
            float(np.abs(original.occupancy - neutral.occupancy).max()))
        self.style_mass_error = max(self.style_mass_error, prefix.style_mass_error, neutral.style_mass_error)
        permitted = t.allowed[np.arange(len(t.node_ids)), action].sum(axis=0)
        serves = np.bincount(t.source, weights=permitted, minlength=len(state.queue)) > 0
        self.pending = {"time": now, "end_time": now + s.interval_seconds,
            "action": action.tolist(), "initial_queue": state.queue.tolist(),
            "eligible": ((t.owner >= 0) & (state.queue >= 3) & serves).tolist(),
            "neutral_queue": neutral.first_queue.tolist(), "prefix_queue": prefix.first_queue.tolist(),
            "neutral_service": neutral.first_served.tolist(), "prefix_service": prefix.first_served.tolist(),
            "baseline_counts": self.counts.copy(), "initial_exclusions": dict(self.exclusions)}

    def before_step(self) -> None:
        self.previous = {str(v): int(lane) for lane in np.flatnonzero(self.live.topology.owner >= 0)
            for v in self.eng.lane.getLastStepVehicleIDs(self.live.topology.lane_ids[lane])}

    def after_step(self) -> None:
        now = float(self.eng.simulation.getTime())
        teleports = set(map(str, self.eng.simulation.getStartingTeleportIDList()))
        alive = set(map(str, self.eng.vehicle.getIDList()))
        for vehicle, lane in self.previous.items():
            if vehicle in teleports:
                reason = "teleport"
            elif vehicle not in alive:
                reason = "disappeared"
            else:
                destination = str(self.eng.vehicle.getLaneID(vehicle))
                if destination == self.live.topology.lane_ids[lane]:
                    continue
                if destination in self.connected.get(lane, set()):
                    self.counts[lane] += 1
                    self.events.write(json.dumps({"time": now, "vehicle": vehicle, "source": lane,
                        "destination": destination, "kind": "confirmed_crossing"}) + "\n")
                    continue
                reason = "unconnected_transition"
            self.exclusions[reason] += 1
            self.events.write(json.dumps({"time": now, "vehicle": vehicle, "source": lane,
                "kind": "excluded", "reason": reason}) + "\n")
        if self.pending is not None and abs(now - self.pending["end_time"]) < 1e-8:
            row = dict(self.pending)
            row["actual_service"] = (self.counts - row.pop("baseline_counts")).tolist()
            row["actual_queue"] = self.physical_queue().tolist()
            initial = row.pop("initial_exclusions")
            row["exclusions"] = {key: self.exclusions[key] - initial[key] for key in self.exclusions}
            self.rows.append(row)
            self.pending = None

    def close(self, directory: Path) -> dict[str, Any]:
        self.events.close()
        with (directory / "forecasts.jsonl").open("x", encoding="utf-8") as handle:
            for row in self.rows:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        return {"halting_count_max_difference": self.halting_max_difference,
            "neutral_limit_max_error": self.neutral_limit_error,
            "style_mass_max_error": self.style_mass_error,
            "forecast_intervals": len(self.rows), "pending_forecast": self.pending is not None,
            "crossing_exclusions": self.exclusions, "lane_ids": list(self.live.topology.lane_ids),
            "owner": self.live.topology.owner.tolist(),
            "phase_served_lanes": [[sorted(set(map(int, self.live.topology.source[
                self.live.topology.allowed[node, action] > 0])))
                for action in range(count)]
                for node, count in enumerate(self.live.topology.action_counts)]}
