"""No traffic: actual configuration, serialization and authorization fixtures."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
import numpy as np
import torch
import yaml

from scripts.run_h32_native_probe import SETTINGS, ROOT, actual_configuration, serial


class ConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = json.loads(SETTINGS.read_text())
        self.reference = yaml.safe_load((ROOT / self.cfg["reference_config"]).read_text())

    def test_exact_native_settings_retained(self) -> None:
        _, _, actual = actual_configuration(self.cfg, self.reference, Path("/tmp/source_fixture_only"))
        self.assertEqual(actual["model"], self.reference["model"])
        self.assertEqual(actual["trainer"], self.reference["trainer"])

    def test_signal_only_flags(self) -> None:
        flags, _, _ = actual_configuration(self.cfg, self.reference, Path("/tmp/source_fixture_only"))
        self.assertTrue(all(flags[k] for k in ("only_signal_control", "disable_route_guidance", "disable_reroute", "disable_dynamic_assignment")))
        self.assertFalse(flags["behavior_reward"]["enabled"])

    def test_exact_fixed_demand_seed_clock(self) -> None:
        _, sim, _ = actual_configuration(self.cfg, self.reference, Path("/tmp/source_fixture_only"))
        self.assertEqual((sim["seed"], sim["interval"], sim["scale"], sim["demand_scale"]), (32101, .5, 1., 1.))

    def test_training_not_authorized(self) -> None:
        self.cfg["policy_training_authorized"] = True
        with self.assertRaises(ValueError): actual_configuration(self.cfg, self.reference, Path("/tmp/source_fixture_only"))

    def test_seed_budget_not_mutable(self) -> None:
        self.cfg["seed"] += 1
        with self.assertRaises(ValueError): actual_configuration(self.cfg, self.reference, Path("/tmp/source_fixture_only"))

    def test_no_reduced_native_rollout(self) -> None:
        self.reference["model"]["update_interval"] = 30
        with self.assertRaises(ValueError): actual_configuration(self.cfg, self.reference, Path("/tmp/source_fixture_only"))

    def test_no_added_workers(self) -> None:
        self.cfg["max_parallel"] = 2
        with self.assertRaises(ValueError): actual_configuration(self.cfg, self.reference, Path("/tmp/source_fixture_only"))

    def test_frozen_frame_serialization(self) -> None:
        frame = {"physical": [torch.tensor([[1., 2.]])], "available": torch.tensor([True]), "raw": np.array([3])}
        converted = serial(frame); frame["physical"][0].fill_(9)
        self.assertEqual(converted, {"physical": [[[1., 2.]]], "available": [True], "raw": [3]})
        self.assertTrue(json.dumps(converted, allow_nan=False))

    def test_no_source_configuration_mutation(self) -> None:
        before = deepcopy(self.reference)
        flags, _, _ = actual_configuration(self.cfg, self.reference, Path("/tmp/source_fixture_only"))
        flags["behavior_state"]["enabled"] = True
        self.assertEqual(self.reference, before)
