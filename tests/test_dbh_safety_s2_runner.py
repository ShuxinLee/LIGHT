import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_dbh_safety_s2 import settings, summarize


class SafetyS2RunnerTests(unittest.TestCase):
    def test_registered_settings_are_frozen(self) -> None:
        config = settings()
        self.assertEqual(config["seeds"], [431, 432, 433])
        self.assertEqual(config["conditions"], {
            "strict_yellow_step0p5": {"strict": True, "step_length": 0.5}
        })
        self.assertFalse(config["control_training_authorized"])

    def test_summary_requires_every_seed_check(self) -> None:
        config = settings()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for seed in config["seeds"]:
                directory = root / f"strict_yellow_step0p5_seed{seed}"
                directory.mkdir()
                row = {
                    "seed": seed, "yellow_runs": 10, "yellow_duration_min": 3.0,
                    "yellow_duration_max": 3.0,
                    "direct_green_to_different_green_violations": 0,
                    "unique_collision_ids": 0, "collision_event_steps": 0,
                    "unique_teleport_ids": 1, "teleport_unique_fraction_departed": 0.001,
                    "departed": 9300, "pending_at_end": 10,
                    "action_schedule_sha256": f"schedule-{seed}",
                }
                (directory / "result.json").write_text(json.dumps(row), encoding="utf-8")
            self.assertEqual(summarize(config, root)["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
