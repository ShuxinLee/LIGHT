"""Actual live configuration source fixtures; no world initialization."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest

from scripts.run_h33_live_gate import actual_configuration
from scripts.audit_h33_live_gate import Rebuild, allowed_support, physical_metrics, scheme_a


class LiveConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.cfg = json.loads((root / "experiments/h33-service-deficit-ppo/settings_live_gate_v1.json").read_text())
        self.native = {"world": {}, "model": {"update_interval": 1024, "ppo_epochs": 4, "batch_size": 64}, "trainer": {}}

    def test_native_budget_and_warnings_flags(self) -> None:
        flags = actual_configuration(self.cfg, self.native)
        self.assertTrue(flags["only_signal_control"])
        self.assertTrue(flags["disable_reroute"])
        self.assertFalse(flags["no_warning"])
        self.assertFalse(flags["behavior_reward"]["enabled"])

    def test_seed_or_short_horizon_changes_rejected(self) -> None:
        for key, value in (("seed", 32102), ("seconds", 300), ("action_ticks", 10), ("max_parallel", 2)):
            cfg = deepcopy(self.cfg)
            cfg[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                actual_configuration(cfg, self.native)

    def test_no_training_authorized(self) -> None:
        cfg = deepcopy(self.cfg)
        cfg["policy_training_authorized"] = True
        with self.assertRaises(ValueError):
            actual_configuration(cfg, self.native)

    def test_cannot_weaken_native_ppo(self) -> None:
        self.native["model"]["update_interval"] = 64
        with self.assertRaises(ValueError):
            actual_configuration(self.cfg, self.native)

    def test_independent_signed_delay_and_node_sum_fixture(self) -> None:
        tick = {"vehicles": {"a": {"speed": 0.}, "b": {"speed": 0.}, "c": {"speed": 12.}},
                "lanes": {"x": {"ids": ["a", "b"], "speed_limit": 10.}, "y": {"ids": ["c"], "speed_limit": 10.}}}
        result = physical_metrics(tick, {"n": [["x"], ["y"]]})
        self.assertEqual(result["queue"], 2.)
        self.assertAlmostEqual(result["delay"], .4)
        tick["lanes"]["x"]["ids"] = []
        self.assertAlmostEqual(physical_metrics(tick, {"n": [["x"], ["y"]]})["delay"], -.1)

    def test_independent_scheme_a_fixture(self) -> None:
        tick = {"detector_queue": {"x": 4, "y": 2}, "detector_count": {"x": 5, "y": 3, "z": 2}}
        self.assertEqual(scheme_a(tick, [["x", "y"]], [["z"]]), -5.)

    def test_independent_oldest_permissive_is_not_skipped(self) -> None:
        rows = [{"movement": "p", "service_actions": [0], "protected_actions": [], "stopped_count": 1,
                 "no_discharge_seconds": 150, "receiver_occupancy": 0.},
                {"movement": "g", "service_actions": [1], "protected_actions": [1], "stopped_count": 1,
                 "no_discharge_seconds": 130, "receiver_occupancy": 0.}]
        allowed, reason, key = allowed_support(rows, {"green": 0, "yellow_target": None, "phase_age": 20}, self.cfg)
        self.assertEqual(allowed, [])
        self.assertEqual(reason, "OVERDUE_MOVEMENT_HAS_NO_PROTECTED_ACTION:p")
        self.assertEqual(key, "p")

    def test_independent_real_event_resets_but_green_does_not(self) -> None:
        link = {"tls": "n", "index": 0, "incoming": "x", "incoming_edge": "e", "receiver": "r", "via": ":v",
                "service": [0], "protected": [0]}
        rebuild = Rebuild([link], self.cfg)
        vehicle = {"lane": "x", "edge": "e", "speed": 0., "style": None, "first_tls": ["n", 0, 1, "r"]}
        def tick(now: float, cars: dict) -> dict:
            return {"time": now, "vehicles": cars, "lanes": {"r": {"occupancy_percent": 0.}}}
        first = rebuild.tick(tick(0., {"a": vehicle, "b": vehicle.copy()}))
        self.assertEqual(first["service_ages"]["n:0"], 0.)
        second = rebuild.tick(tick(.5, {"a": vehicle, "b": vehicle.copy()}))
        self.assertEqual(second["service_ages"]["n:0"], .5)
        crossing = dict(vehicle, lane=":v", edge=":e", speed=1., first_tls=None)
        third = rebuild.tick(tick(1., {"a": crossing, "b": vehicle.copy()}))
        self.assertEqual(third["discharged"]["n:0"], 1)
        self.assertEqual(third["service_ages"]["n:0"], 0.)
        self.assertEqual(third["behavior"]["n"], [0.] * 12)


if __name__ == "__main__":
    unittest.main()
