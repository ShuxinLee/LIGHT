"""H27 read-only actual phase-application clocks; never used by the planner."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from utils.traffic.service_parameter_validation import ParameterDiagnostics


def initial_queue(vehicles: list[dict[str, Any]], incoming: str) -> list[dict[str, Any]]:
    return sorted((dict(v) for v in vehicles if v["incoming"] == incoming
                   and v["distance"] <= 80.0 and v["speed"] < 0.1),
                  key=lambda v: (v["distance"], v["vehicle"]))


class ClockDiagnostics(ParameterDiagnostics):
    def __init__(self, live: Any, directory: Path) -> None:
        super().__init__(live, directory)
        from scripts import run_h22_high_res_service_trace as raw
        raw.STEP_LENGTH = 0.5
        self.corrected_directory = directory / "post_command_trace"
        self.corrected_directory.mkdir()
        self.corrected = raw.HighResolutionTraceCollector(live.world, self.corrected_directory)
        self.clock = (directory / "phase_clock.jsonl").open("x", encoding="utf-8")
        self.positions = (directory / "vehicle_ticks.jsonl").open("x", encoding="utf-8")
        (directory / "controlled_links.json").write_text(json.dumps(self.corrected.links), encoding="utf-8")
        self.previous_post: dict[str, str] | None = None
        self.pre: dict[str, str] = {}
        self.clock_ticks = 0
        self.world = live.world
        self.original_step_sim = self.world.step_sim
        self.world.step_sim = self._step_sim

    def signals(self) -> dict[str, str]:
        return {node: str(self.world.eng.trafficlight.getRedYellowGreenState(node))
                for node in self.corrected.intersections}

    def before_step(self) -> None:
        self.pre = self.signals()
        super().before_step()

    def _step_sim(self) -> Any:
        eng = self.world.eng
        start = float(eng.simulation.getTime())
        post = self.signals()
        self.corrected.before_step()
        vehicles = []
        for vehicle, v in self.corrected.previous.items():
            length = float(eng.lane.getLength(v["incoming"]))
            vehicles.append({"vehicle": vehicle, **{k: v[k] for k in ("incoming", "distance", "speed", "type")},
                             "lane_length": length, "position": length - v["distance"]})
        onsets = []
        for lane, links in self.corrected.links.items():
            for node, index, outgoing, via in links:
                previous_green = self.previous_post is not None and self.previous_post[node][index] in "Gg"
                if post[node][index] not in "Gg" or previous_green:
                    continue
                receiving = list(map(str, eng.lane.getLastStepVehicleIDs(outgoing)))
                onsets.append({"intersection": node, "link_index": index, "incoming": lane,
                    "outgoing": outgoing, "via": via, "left_censored": self.previous_post is None,
                    "initial_queue": initial_queue(vehicles, lane),
                    "receiving": {"lane": outgoing, "length": float(eng.lane.getLength(outgoing)),
                        "vehicles": receiving, "vehicle_count": len(receiving),
                        "halting_count": int(eng.lane.getLastStepHaltingNumber(outgoing))}})
        result = self.original_step_sim()
        self.corrected.after_step()
        end = float(eng.simulation.getTime())
        alive = set(map(str, eng.vehicle.getIDList()))
        after = [{"vehicle": v["vehicle"],
                  "lane": str(eng.vehicle.getLaneID(v["vehicle"])) if v["vehicle"] in alive else None}
                 for v in vehicles]
        self.positions.write(json.dumps({"start": start, "end": end, "before": vehicles,
            "after": after, "teleports": list(map(str, eng.simulation.getStartingTeleportIDList()))},
            allow_nan=False) + "\n")
        self.clock.write(json.dumps({"time": start, "end_time": end, "pre_command": self.pre,
            "post_command": post, "post_simulation": self.signals(), "onsets": onsets},
            allow_nan=False) + "\n")
        self.previous_post = post
        self.clock_ticks += 1
        return result

    def close(self, directory: Path) -> dict[str, Any]:
        self.world.step_sim = self.original_step_sim
        self.clock.close()
        self.positions.close()
        audit = self.corrected.close()
        (self.corrected_directory / "trace_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        return {**super().close(directory), "post_command_trace": audit, "clock_ticks": self.clock_ticks,
                "clock_measurement_only": True, "behavior_parameter_fits": 0}
