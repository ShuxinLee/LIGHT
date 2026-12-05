from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.run_dbh_safety_s1 import is_green, runtime_config, schedule, settings


class SafetyS1RunnerTests(unittest.TestCase):
    def test_registered_s1_settings_are_frozen(self) -> None:
        config = settings()
        self.assertEqual(config["seeds"], [421, 422, 423])
        self.assertEqual(config["physical_seconds"], 3600)
        self.assertEqual(config["decision_interval_seconds"], 10)
        self.assertFalse(config["control_training_authorized"])
        self.assertEqual(set(config["conditions"]), {
            "legacy_step1p0", "strict_step1p0", "legacy_step0p5", "strict_step0p5"
        })

    def test_action_schedule_is_reproducible_and_seed_specific(self) -> None:
        config = settings()
        first = schedule(421, config)
        self.assertTrue(np.array_equal(first, schedule(421, config)))
        self.assertFalse(np.array_equal(first, schedule(422, config)))
        self.assertEqual(first.shape, (360, config["intersections"]))

    def test_green_state_classifier_excludes_yellow(self) -> None:
        self.assertTrue(is_green("GGrr"))
        self.assertTrue(is_green("ggrr"))
        self.assertFalse(is_green("yyrr"))
        self.assertFalse(is_green("rrrr"))

    def test_runtime_config_is_isolated_and_uses_factor_step(self) -> None:
        config = settings()
        source = Path(config["sim_config"])
        before = source.read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            runtime = runtime_config(config, directory, "strict_step0p5", 421)
            text = (directory / "runtime.sumocfg").read_text(encoding="utf-8")
        self.assertTrue(runtime.exists() is False)
        self.assertIn('step-length value="0.5"', text)
        self.assertIn('seed value="421"', text)
        self.assertIn('scale value="1"', text)
        self.assertEqual(source.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
