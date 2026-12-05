"""Causal source fixtures, not observed traffic or control evidence."""

from __future__ import annotations

from copy import deepcopy
import unittest
from types import SimpleNamespace

import numpy as np

from utils.traffic.h33_causal_telemetry import CausalTelemetry, NativeMovement, incoming_metrics, runtime_layout
from utils.traffic.service_deficit_ppo import GovernorSettings


LAYOUT = (NativeMovement("J1", 0, "in_0", "out_0", ":J1_0", "in", (0,), (0,)),
          NativeMovement("J1", 1, "in_1", "out_1", ":J1_1", "in", (0, 1, 2, 3), ()))


def tick(now: float, *, lane: str = "in_0", edge: str = "in", speed: float = 0.,
         intent: int = 0, present: bool = True, occupancy: float = 50.) -> dict:
    vehicle = {"lane": lane, "edge": edge, "speed": speed, "position": 1., "style": 2,
               "type": "behavior_aggressive", "first_tls": ["J1", intent, 10., "G"] if edge == "in" else None}
    lanes = {name: {"ids": ["v"] if present and lane == name else [], "length": 100.,
                    "speed_limit": 10., "occupancy_percent": occupancy} for name in ("in_0", "in_1", "out_0", "out_1")}
    return {"time": now, "vehicles": {"v": vehicle} if present else {}, "lanes": lanes, "phases": {}}


class CausalTelemetryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.observer = CausalTelemetry(LAYOUT, GovernorSettings(10., 120., .9))

    def test_new_stopped_vehicle_is_lower_bound_zero(self) -> None:
        r = self.observer.observe(tick(200.))
        self.assertEqual(r["service_ages"]["J1:0"], 0)
        self.assertEqual(r["observed_stopped_seconds"]["v"], 0)

    def test_continuous_stopped_duration_and_percent_normalization(self) -> None:
        self.observer.observe(tick(0.))
        r = self.observer.observe(tick(.5, occupancy=90.))
        self.assertEqual(r["observed_stopped_seconds"]["v"], .5)
        self.assertEqual(r["status"]["J1"][0].receiver_occupancy, .9)
        self.assertAlmostEqual(r["behavior"]["J1"][2], (2 / 3) * .5 / 120, places=8)

    def test_green_is_not_discharge(self) -> None:
        self.observer.observe(tick(0.))
        for i in range(1, 261):
            r = self.observer.observe(tick(i * .5))
        self.assertEqual(r["events"], [])
        self.assertEqual(r["service_ages"]["J1:0"], 130.)

    def test_incoming_to_via_is_verified_once(self) -> None:
        self.observer.observe(tick(0.))
        r = self.observer.observe(tick(.5, lane=":J1_0", edge=":J1"))
        self.assertEqual(r["discharged"]["J1:0"], 1)
        self.assertEqual(r["events"][0]["source"], "ACTUAL_INCOMING_TO_VIA")
        r = self.observer.observe(tick(1., lane=":J1_0", edge=":J1"))
        self.assertEqual(sum(r["discharged"].values()), 0)

    def test_direct_receiver_needs_previous_observed_intent(self) -> None:
        self.observer.observe(tick(0.))
        r = self.observer.observe(tick(.5, lane="out_0", edge="out"))
        self.assertEqual(r["discharged"]["J1:0"], 1)
        self.assertEqual(r["events"][0]["source"], "OBSERVED_DIRECT_RECEIVER_WITH_PRIOR_INTENT")

    def test_disappearance_does_not_count_discharge(self) -> None:
        self.observer.observe(tick(0.))
        r = self.observer.observe(tick(.5, present=False))
        self.assertEqual(r["events"], [])

    def test_same_edge_lane_change_is_not_discharge(self) -> None:
        self.observer.observe(tick(0.))
        r = self.observer.observe(tick(.5, lane="in_1", intent=1))
        self.assertEqual(r["events"], [])
        self.assertEqual(r["intent"]["v"], "J1:1")

    def test_actual_crossing_can_disagree_with_earlier_intent(self) -> None:
        self.observer.observe(tick(0.))
        r = self.observer.observe(tick(.5, lane=":J1_1", edge=":J1"))
        self.assertFalse(r["events"][0]["intent_agreement"])
        self.assertEqual(r["discharged"]["J1:1"], 1)

    def test_missing_intent_fails_without_topology_fabrication(self) -> None:
        raw = tick(0.)
        raw["vehicles"]["v"]["first_tls"] = None
        with self.assertRaisesRegex(ValueError, "INTENT_UNAVAILABLE"):
            self.observer.observe(raw)

    def test_missing_label_is_zero_not_global_proportion(self) -> None:
        raw = tick(0.)
        raw["vehicles"]["v"]["style"] = None
        self.observer.observe(raw)
        raw = deepcopy(raw)
        raw["time"] = .5
        r = self.observer.observe(raw)
        self.assertTrue(np.array_equal(r["behavior"]["J1"], np.zeros(12)))

    def test_stop_time_accumulates_only_fully_observed_stopped_intervals(self) -> None:
        self.observer.observe(tick(0.))
        self.observer.observe(tick(.5))
        self.observer.observe(tick(1., speed=2.))
        r = self.observer.observe(tick(1.5))
        self.assertEqual(r["observed_stopped_seconds"]["v"], .5)
        r = self.observer.observe(tick(2.))
        self.assertEqual(r["observed_stopped_seconds"]["v"], 1.)

    def test_signed_delay_and_stopped_sum_not_lane_average(self) -> None:
        raw = tick(0., speed=12.)
        r = incoming_metrics(raw, {"J1": [["in_0", "in_1"]]})
        self.assertAlmostEqual(r["delay"], -.1)
        self.assertEqual(r["queue"], 0)
        raw["vehicles"]["v"]["speed"] = 0.
        raw["vehicles"]["w"] = dict(raw["vehicles"]["v"])
        raw["lanes"]["in_0"]["ids"] = ["v", "w"]
        self.assertEqual(incoming_metrics(raw, {"J1": [["in_0", "in_1"]]})["queue"], 2)

    def test_clock_and_nonfinite_occupancy_fail(self) -> None:
        self.observer.observe(tick(0.))
        with self.assertRaises(ValueError):
            self.observer.observe(tick(0.))
        with self.assertRaises(ValueError):
            self.observer.observe(tick(.5, occupancy=float("nan")))

    def test_runtime_native_layout_distinguishes_protected_and_permissive(self) -> None:
        nodes = [SimpleNamespace(id=f"J{i}", green_phases=[SimpleNamespace(state=s)
                 for s in ("Gs", "rs", "Gs", "rs")]) for i in range(16)]
        engine = SimpleNamespace(trafficlight=SimpleNamespace(getControlledLinks=lambda tls:
            [(('in_0', 'out_0', ':' + tls + '_0'),), (('in_1', 'out_1', ':' + tls + '_1'),)]),
            lane=SimpleNamespace(getEdgeID=lambda lane: lane.split('_')[0]))
        rows = runtime_layout(engine, nodes)
        self.assertEqual(len(rows), 32)
        self.assertEqual(rows[0].protected, (0, 2))
        self.assertEqual(rows[1].protected, ())
        self.assertEqual(rows[1].service, (0, 1, 2, 3))

    def test_incomplete_all16_layout_rejected(self) -> None:
        with self.assertRaises(ValueError):
            runtime_layout(SimpleNamespace(), [])

    def test_missing_tick_cannot_extrapolate_stopped_duration(self) -> None:
        self.observer.observe(tick(0.))
        with self.assertRaisesRegex(ValueError, "TICK_GAP"):
            self.observer.observe(tick(2.))


if __name__ == "__main__":
    unittest.main()
