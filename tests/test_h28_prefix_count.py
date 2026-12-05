"""H28 synthetic unit fixtures only; no retired or formal simulation seeds."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.analyze_h28_prefix_count import label_run, summary_for
from scripts.audit_h28_prefix_count_independent import independent_count, raw_median
from utils.traffic.shared_startup_prefix_count import PrefixCountDiagnostics, decision_end, observed_episode, prefix_count, validate_profile
from utils.traffic.service_parameter_validation import ParameterDiagnostics


class PrefixCountTest(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = {"tau": 1.0, "pooled_h": 2.0,
                        "style_h": {"calm": 3.0, "neutral": 2.0, "aggressive": 1.0}}

    def test_known_decision_boundary(self) -> None:
        self.assertEqual([decision_end(t) for t in (0, 3, 9.5, 10, 13)], [10, 10, 10, 20, 20])

    def test_bad_clock(self) -> None:
        for t in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                decision_end(t)

    def test_discrete_first_latency_not_fluid_loss(self) -> None:
        styles = ["neutral"] * 3
        self.assertEqual([prefix_count(styles, t, self.profile, False) for t in (0, .5, 1, 2.5, 3, 5, 30)],
                         [0, 0, 1, 1, 2, 3, 3])

    def test_headway_uses_follower_not_leader(self) -> None:
        self.assertEqual(prefix_count(["calm", "aggressive", "neutral"], 4, self.profile, True), 3)
        self.assertEqual(prefix_count(["aggressive", "calm", "neutral"], 4, self.profile, True), 2)

    def test_shared_tau(self) -> None:
        self.assertEqual([prefix_count([s], 1, self.profile, True) for s in self.profile["style_h"]], [1, 1, 1])

    def test_empty_queue(self) -> None:
        self.assertEqual(prefix_count([], 10, self.profile, True), 0)

    def test_invalid_styles_window(self) -> None:
        for styles, seconds in ((["unknown"], 1), (["calm"], -1), ([], float("nan"))):
            with self.assertRaises(ValueError):
                prefix_count(styles, seconds, self.profile, True)

    def test_no_fallback_invalid_profile(self) -> None:
        for value in (0, -1, float("inf"), float("nan")):
            p = copy.deepcopy(self.profile)
            p["tau"] = value
            with self.assertRaises(ValueError):
                validate_profile(p)
        p = copy.deepcopy(self.profile)
        p["style_h"].pop("calm")
        with self.assertRaises(ValueError):
            validate_profile(p)

    def test_exact_zero_neutral_and_independent_arithmetic(self) -> None:
        rng = random.Random(7)
        neutral = {**self.profile, "style_h": {s: 2.0 for s in self.profile["style_h"]}}
        for _ in range(100):
            styles = rng.choices(list(self.profile["style_h"]), k=rng.randrange(20))
            window = rng.randrange(21) / 2
            self.assertEqual(prefix_count(styles, window, neutral, True), prefix_count(styles, window, neutral, False))
            for behavior in (True, False):
                self.assertEqual(prefix_count(styles, window, self.profile, behavior),
                                 independent_count(styles, window, self.profile, behavior))

    def test_json_profile_roundtrip(self) -> None:
        self.assertEqual(self.profile, json.loads(json.dumps(self.profile, allow_nan=False)))

    def onset(self, styles: list[str] | None = None) -> dict:
        return {"initial_queue": [{"vehicle": f"v{i}", "type": "behavior_" + s} for i, s in enumerate(styles or ["calm", "neutral", "aggressive"])],
            "left_censored": False, "intersection": "n", "link_index": 0, "incoming": "in", "outgoing": "out",
            "receiving": {"vehicle_count": 20}}

    def test_admission_and_tie(self) -> None:
        row = observed_episode(3, self.onset(), True, "g", self.profile)
        self.assertTrue(row["eligible"])
        self.assertEqual(row["majority_style"], "mixed_tie")
        self.assertEqual(row["window_seconds"], 7)
        self.assertEqual(row["receiving_vehicle_count"], 20)
        self.assertTrue(row["prediction_before_simulation"])

    def test_future_fields_cannot_change_admission(self) -> None:
        onset = self.onset()
        first = observed_episode(3, onset, True, "G", self.profile)
        onset.update(actual_green_end=3.5, actual_first_latency=1000, future_arrivals=999)
        self.assertEqual(first, observed_episode(3, onset, True, "G", self.profile))

    def test_all_ineligibility_reasons_preserved(self) -> None:
        onset = self.onset(["unknown"])
        onset["left_censored"] = True
        row = observed_episode(0, onset, False, "G", self.profile)
        self.assertEqual(len(row["ineligibility_reasons"]), 4)
        self.assertIsNone(row["pooled_count"])

    def test_calibration_has_no_invented_predictions(self) -> None:
        row = observed_episode(3, self.onset(), True, "G", None)
        self.assertTrue(row["eligible"])
        self.assertIsNone(row["pooled_count"])
        self.assertIsNone(row["profile_sha256"])

    def fixture_labels(self, interrupted: bool = False, censor: str | None = None,
                       crossing: bool = False, duration: float = 10) -> list[dict]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "post_command_trace").mkdir()
            clocks = [{"time": i / 2, "end_time": (i + 1) / 2,
                       "post_command": {"n": "r" if interrupted and i == 9 else "G"}}
                      for i in range(int(duration * 2))]
            events = [{"intersection": "n", "link_index": 0, "incoming": "in", "outgoing": "out",
                       "vehicle": "v0", "start": 3.5, "end": 4}] if crossing else []
            exclusions = [{"before": {"vehicle": "v0"}, "start": 4, "end": 4.5, "reason": censor}] if censor else []
            for suffix, rows in (("phase_clock.jsonl", clocks), ("post_command_trace/crossings.jsonl", events),
                                 ("independent_transition_exclusions.jsonl", exclusions),
                                 ("causal_prefix_predictions.jsonl", [observed_episode(3, self.onset(), True, "G", self.profile)])):
                (path / suffix).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            return label_run(path, 0)

    def test_zero_discharge_is_label_not_missing(self) -> None:
        row = self.fixture_labels()[0]
        self.assertTrue(row["label_available"])
        self.assertEqual(row["actual_count"], 0)
        self.assertGreater(row["pooled_absolute_error"], 0)

    def test_only_initial_ids_and_known_window(self) -> None:
        self.assertEqual(self.fixture_labels(crossing=True)[0]["actual_count"], 1)

    def test_missing_not_zero(self) -> None:
        for reason in ("teleport", "ambiguous", "disappeared"):
            row = self.fixture_labels(censor=reason)[0]
            self.assertFalse(row["label_available"])
            self.assertIsNone(row["actual_count"])
            self.assertEqual(row["censoring_reasons"], [reason])

    def test_green_interruption_failure_not_dropped(self) -> None:
        rows = self.fixture_labels(interrupted=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label_status"], "GREEN_INTERRUPTION_CAUSALITY_FAILURE")
        self.assertEqual(summary_for(rows)["green_interruptions"], 1)

    def test_right_censoring(self) -> None:
        row = self.fixture_labels(duration=5)[0]
        self.assertEqual(row["label_status"], "RIGHT_CENSORED")

    def test_lateral_move_not_hard_case_filter(self) -> None:
        row = self.fixture_labels(censor="lane_change_or_unknown")[0]
        self.assertTrue(row["label_available"])
        self.assertEqual(row["lateral_transition_count"], 1)

    def test_independent_median(self) -> None:
        self.assertEqual(raw_median([4, 1, 2]), 2)
        self.assertEqual(raw_median([4, 1, 2, 3]), 2.5)

    def test_no_scored_windows_report_missing(self) -> None:
        summary = summary_for([])
        self.assertIsNone(summary["pooled_mae"])
        self.assertIsNone(summary["gain_pct"])
        self.assertEqual(summary["available_eligible"], 0)

    def test_live_prediction_written_before_simulation(self) -> None:
        now, signal, crossed = [3.0], ["r"], [False]
        ids = ["v0", "v1", "v2"]
        simulation = SimpleNamespace(getTime=lambda: now[0], getStartingTeleportIDList=lambda: [],
                                     getDepartedIDList=lambda: [], getCollidingVehiclesIDList=lambda: [])
        trafficlight = SimpleNamespace(getControlledLinks=lambda node: [[("in", "out", ":via")]],
            getRedYellowGreenState=lambda node: signal[0])
        lane = SimpleNamespace(getLength=lambda lane: 100,
            getLastStepVehicleIDs=lambda lane: ids if lane == "in" and not crossed[0] else [],
            getLastStepHaltingNumber=lambda lane: len(ids) if lane == "in" and not crossed[0] else 0)
        vehicles = SimpleNamespace(getLanePosition=lambda v: 98 - ids.index(v) * 8, getSpeed=lambda v: 0,
            getTypeID=lambda v: "behavior_calm", getIDList=lambda: ids,
            getLaneID=lambda v: ":via" if crossed[0] else "in")
        with tempfile.TemporaryDirectory() as tmp, patch.object(ParameterDiagnostics, "__init__", return_value=None), \
                patch.object(ParameterDiagnostics, "before_step"), patch.object(ParameterDiagnostics, "close", return_value={}):
            directory = Path(tmp)
            holder = []

            def advance() -> None:
                self.assertEqual(holder[0].prediction_episodes, 1)
                holder[0].predictions.flush()
                raw = json.loads((directory / "causal_prefix_predictions.jsonl").read_text())
                self.assertEqual(raw["time"], 3.0)
                self.assertEqual(raw["initial_queue_count"], 3)
                self.assertTrue(raw["eligible"])
                now[0] += .5
                crossed[0] = True

            world = SimpleNamespace(eng=SimpleNamespace(simulation=simulation, trafficlight=trafficlight,
                lane=lane, vehicle=vehicles), intersections=[SimpleNamespace(id="n")], step_sim=advance)
            diagnostic = PrefixCountDiagnostics(SimpleNamespace(world=world), directory, self.profile)
            holder.append(diagnostic)
            diagnostic.previous_post = {"n": "r"}
            diagnostic.before_step()
            signal[0] = "G"
            world.step_sim()
            diagnostic.close(directory)
            self.assertIs(world.step_sim, advance)


if __name__ == "__main__":
    unittest.main()
