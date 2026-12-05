from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.analyze_h27_service_clock import describe_run
from scripts.audit_h27_service_clock_independent import audit_run
from utils.traffic.service_clock_diagnostics import ClockDiagnostics, initial_queue
from utils.traffic.service_parameter_validation import ParameterDiagnostics


def vehicle(identifier: str, distance: float, speed: float = 0, style: str = "calm") -> dict:
    return {"vehicle": identifier, "incoming": "in", "distance": distance, "speed": speed,
            "type": "behavior_" + style, "lane_length": 100, "position": 100 - distance}


def fixture(directory: Path, events: list[tuple[str, float, str]], left: bool = False) -> None:
    clocks = []
    for tick in range(37):
        now = tick / 2
        post = "G" if 1 <= now < 18 else "r"
        old = "G" if 1.5 <= now <= 18 else "r"
        clocks.append({"time": now, "end_time": now + .5, "post_command": {"node": post},
            "pre_command": {"node": old}, "post_simulation": {"node": post},
            "onsets": [{"intersection": "node", "link_index": 0, "incoming": "in", "outgoing": "out",
                "via": ":via", "left_censored": left,
                "initial_queue": [vehicle(f"v{n}", n * 7 + 2) for n in range(6)],
                "receiving": {"vehicle_count": 0}}] if now == 1 else []})
    (directory / "phase_clock.jsonl").write_text("\n".join(map(json.dumps, clocks)), encoding="utf-8")
    sub = directory / "post_command_trace"
    sub.mkdir()
    values = [{"vehicle": v, "intersection": "node", "link_index": 0, "incoming": "in",
               "outgoing": "out", "via": ":via", "start": t - .5, "end": t,
               "signal_before": "G", "signal_after": "G", "type": "behavior_" + s}
              for v, t, s in events]
    (sub / "crossings.jsonl").write_text("\n".join(map(json.dumps, values)), encoding="utf-8")


class ServiceClockTests(unittest.TestCase):
    def test_queue_strict_speed_and_front_order(self) -> None:
        values = [vehicle("far", 80), vehicle("front", 2), vehicle("moving", 1, .1), vehicle("outside", 81)]
        self.assertEqual([v["vehicle"] for v in initial_queue(values, "in")], ["front", "far"])

    def test_first_latency_not_fluid_intercept_and_no_clipping(self) -> None:
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            fixture(directory, [(f"v{n}", 2 + n * 3, "calm") for n in range(6)])
            row = describe_run(directory, 1640)[0]
            self.assertEqual(row["first_status"], "ELIGIBLE_FRONTMOST_FIRST_DISCHARGE")
            self.assertEqual(row["first_latency_seconds"], 1)
            self.assertEqual(row["observer_lag_seconds"], .5)
            self.assertEqual(row["later_headway_seconds"], 3)
            self.assertEqual([row[f"intercept_rank{n}_seconds"] for n in (4, 5, 6)], [-2, -2, -2])

    def test_later_arrival_cannot_replace_missing_leader(self) -> None:
        with TemporaryDirectory() as temp:
            fixture(Path(temp), [("arrival", 2, "calm")])
            row = describe_run(Path(temp), 1640)[0]
            self.assertEqual(row["first_status"], "NO_FRONTMOST_MOVEMENT_CROSSING")
            self.assertIsNone(row["first_latency_seconds"])

    def test_left_censored_and_reordered_preserved(self) -> None:
        with TemporaryDirectory() as temp:
            fixture(Path(temp), [("v0", 2, "calm")], left=True)
            self.assertEqual(describe_run(Path(temp), 1640)[0]["first_status"], "LEFT_CENSORED_INITIAL_GREEN")
        with TemporaryDirectory() as temp:
            fixture(Path(temp), [("v1", 2, "calm"), ("v0", 3, "calm")])
            self.assertEqual(describe_run(Path(temp), 1640)[0]["first_status"], "FRONTMOST_NOT_FIRST_MOVEMENT_CROSSING")

    def test_mixed_styles_do_not_become_same_style_evidence(self) -> None:
        with TemporaryDirectory() as temp:
            fixture(Path(temp), [(f"v{n}", 2 + n * 3, "aggressive" if n == 5 else "calm") for n in range(6)])
            row = describe_run(Path(temp), 1640)[0]
            self.assertEqual(row["sequence_status"], "SAME_MOVEMENT_MIXED_STYLE_INITIAL_PREFIX")
            self.assertEqual(row["intercept_rank6_seconds"], -2)

    def test_wrapper_reads_actual_post_command_and_restores_world(self) -> None:
        now, signal, crossed = [0.0], ["r"], [False]
        simulation = SimpleNamespace(getTime=lambda: now[0], getDepartedIDList=lambda: [],
            getStartingTeleportIDList=lambda: [], getCollidingVehiclesIDList=lambda: [])
        trafficlight = SimpleNamespace(getControlledLinks=lambda node: [[("in", "out", ":via")]],
            getRedYellowGreenState=lambda node: signal[0])
        lane = SimpleNamespace(getLength=lambda lane: 100,
            getLastStepVehicleIDs=lambda lane: ["leader"] if lane == "in" and not crossed[0] else [],
            getLastStepHaltingNumber=lambda lane: int(lane == "in" and not crossed[0]))
        vehicles = SimpleNamespace(getLanePosition=lambda v: 98, getSpeed=lambda v: 0,
            getTypeID=lambda v: "behavior_calm", getIDList=lambda: ["leader"],
            getLaneID=lambda v: ":via" if crossed[0] else "in")

        def advance() -> None:
            now[0] += .5
            crossed[0] = True

        world = SimpleNamespace(eng=SimpleNamespace(simulation=simulation, trafficlight=trafficlight,
            lane=lane, vehicle=vehicles), intersections=[SimpleNamespace(id="node")], step_sim=advance)
        live = SimpleNamespace(world=world)
        with TemporaryDirectory() as temp, patch.object(ParameterDiagnostics, "__init__", return_value=None), \
                patch.object(ParameterDiagnostics, "before_step"), patch.object(ParameterDiagnostics, "close", return_value={}):
            directory = Path(temp)
            diagnostic = ClockDiagnostics(live, directory)
            diagnostic.before_step()
            signal[0] = "G"
            world.step_sim()
            diagnostic.close(directory)
            row = json.loads((directory / "phase_clock.jsonl").read_text())
            crossing = json.loads((directory / "post_command_trace/crossings.jsonl").read_text())
            self.assertEqual(row["pre_command"]["node"], "r")
            self.assertEqual(row["post_command"]["node"], "G")
            self.assertEqual(row["end_time"], .5)
            self.assertEqual(crossing["signal_before"], "G")
            self.assertEqual(row["onsets"][0]["initial_queue"][0]["vehicle"], "leader")
            self.assertIs(world.step_sim, advance)

    def test_independent_audit_reconstructs_raw_crossing_and_rejects_corruption(self) -> None:
        def generate(directory: Path, corrupt: bool) -> None:
            trace = directory / "post_command_trace"
            trace.mkdir()
            links = {"in": [["n0", 0, "out", ":via"]]}
            (directory / "controlled_links.json").write_text(json.dumps(links))
            clocks, positions = [], []
            previous = {f"n{n}": "r" for n in range(16)}
            for tick in range(4):
                states = {f"n{n}": "r" for n in range(16)}
                states["n0"] = "G" if tick in (1, 2) else "r"
                before = [vehicle("v0", 2)] if tick < 2 else []
                onset = [{"intersection": "n0", "link_index": 0, "incoming": "in", "outgoing": "out",
                          "via": ":via", "left_censored": False, "initial_queue": before}] if tick == 1 else []
                clocks.append({"time": tick / 2, "end_time": (tick + 1) / 2, "pre_command": previous,
                    "post_command": states, "post_simulation": states, "onsets": onset})
                positions.append({"start": tick / 2, "end": (tick + 1) / 2, "before": before,
                    "after": [{"vehicle": "v0", "lane": ":via" if tick == 1 else "in"}] if before else [],
                    "teleports": []})
                previous = states
            crossing = {"vehicle": "v0", "type": "behavior_aggressive" if corrupt else "behavior_calm",
                "intersection": "n0", "link_index": 0, "incoming": "in", "outgoing": "out", "via": ":via",
                "observed_destination": ":via", "start": .5, "end": 1, "distance_before": 2,
                "speed_before": 0, "signal_before": "G", "signal_after": "G"}
            for file, rows in ((directory / "phase_clock.jsonl", clocks), (directory / "vehicle_ticks.jsonl", positions),
                               (trace / "crossings.jsonl", [crossing])):
                file.write_text("\n".join(map(json.dumps, rows)))

        for corrupt in (False, True):
            with TemporaryDirectory() as temp:
                generate(Path(temp), corrupt)
                result = audit_run(Path(temp), 2)
                self.assertEqual(result["passed"], not corrupt)
                if corrupt:
                    self.assertIn("every confirmed crossing independently reconstructed", result["failures"])


if __name__ == "__main__":
    unittest.main()
