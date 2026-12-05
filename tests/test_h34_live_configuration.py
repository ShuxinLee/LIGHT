"""H34 actual configuration and independent accounting fixtures, no simulator."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import unittest

from scripts.run_h34_live_gate import actual_configuration, invariant_alarms
from scripts.audit_h34_live_gate import alarm_reference, support_reference, physical_metrics, scheme_a
from utils.traffic.native_actuation_domain import read_domain, domain_support
from utils.traffic.service_deficit_ppo import GovernorSettings, MovementStatus


class H34LiveTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.cfg = json.loads((root / "experiments/h34-native-actuation-domain/settings_live_gate_v1.json").read_text())
        self.native = {"world": {}, "model": {"update_interval": 1024, "ppo_epochs": 4, "batch_size": 64}}
        self.domains = read_domain(root / self.cfg["network_file"])
        self.roles = {key: asdict(value) for key, value in self.domains.items()}
        self.rows = [MovementStatus(key, value.service, value.protected, 2, 150., 180., .2) for key, value in self.domains.items() if value.tls == "J7"]

    def test_fresh_seed_full_budget_warnings_and_only_signal(self) -> None:
        flags = actual_configuration(self.cfg, self.native)
        self.assertEqual(flags["seed"], 34101)
        self.assertTrue(flags["only_signal_control"])
        self.assertTrue(flags["disable_reroute"])
        self.assertFalse(flags["no_warning"])
        self.assertFalse(flags["behavior_reward"]["enabled"])

    def test_budget_or_worker_changes_rejected(self) -> None:
        for key, value in (("seed", 33101), ("seconds", 300), ("action_ticks", 10), ("max_parallel", 2), ("torch_threads", 2)):
            cfg = deepcopy(self.cfg)
            cfg[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                actual_configuration(cfg, self.native)

    def test_unregistered_training_rejected(self) -> None:
        cfg = deepcopy(self.cfg)
        cfg["policy_training_authorized"] = True
        with self.assertRaises(ValueError):
            actual_configuration(cfg, self.native)

    def test_native_ppo_not_weakened(self) -> None:
        self.native["model"]["update_interval"] = 64
        with self.assertRaises(ValueError):
            actual_configuration(self.cfg, self.native)

    def test_thresholds_not_changed(self) -> None:
        cfg = deepcopy(self.cfg)
        cfg["service_deadline_seconds"] = 180.
        with self.assertRaises(ValueError):
            actual_configuration(cfg, self.native)

    def test_all_invariant_alarms_match_independent_formula(self) -> None:
        observed = invariant_alarms({"J7": self.rows}, self.domains, self.cfg)
        expected = alarm_reference([asdict(row) for row in self.rows], self.roles, self.cfg)
        self.assertEqual(observed, expected)
        self.assertEqual(len(observed), 4)
        self.assertTrue(all(row["deadline_exceeded"] for row in observed))
        self.assertTrue(any(row["movement"] == "J7:9" for row in observed))

    def test_below_deadline_invariant_queue_not_dropped(self) -> None:
        rows = [MovementStatus(row.movement, row.service_actions, row.protected_actions, row.stopped_count, 10., 15., .95) for row in self.rows]
        alarms = invariant_alarms({"J7": rows}, self.domains, self.cfg)
        self.assertEqual(len(alarms), 4)
        self.assertTrue(all(not row["deadline_exceeded"] and row["receiver_exceeded"] for row in alarms))

    def test_domain_support_matches_independent_formula(self) -> None:
        phase = {"green": 2, "phase_age": 20., "yellow_target": None}
        actual = domain_support(self.rows, self.domains, 2, 20., GovernorSettings(10., 120., .9))
        expected = support_reference([asdict(row) for row in self.rows], phase, self.roles, self.cfg)
        self.assertEqual((list(actual.allowed), actual.reason, actual.urgent_movement), expected)

    def test_all_movement_queue_and_signed_delay_kept(self) -> None:
        tick = {"vehicles": {"a": {"speed": 0.}, "b": {"speed": 12.}},
            "lanes": {"x": {"ids": ["a"], "speed_limit": 10.}, "y": {"ids": ["b"], "speed_limit": 10.}}}
        metric = physical_metrics(tick, {"n": [["x"], ["y"]]})
        self.assertEqual(metric["queue"], 1.)
        self.assertAlmostEqual(metric["delay"], .4)
        tick["lanes"]["x"]["ids"] = []
        self.assertAlmostEqual(physical_metrics(tick, {"n": [["x"], ["y"]]})["delay"], -.1)

    def test_native_float32_scheme_a_not_domain_filtered(self) -> None:
        tick = {"detector_queue": {"x": 4, "y": 2}, "detector_count": {"x": 5, "y": 3, "z": 2}}
        self.assertEqual(scheme_a(tick, [["x", "y"]], [["z"]]), -5.)


if __name__ == "__main__":
    unittest.main()
