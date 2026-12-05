from pathlib import Path
import unittest

from scripts.audit_b28_checkpoint_compatibility import (
    EXPECTED_ACTION_DIM,
    EXPECTED_AGENTS,
    NETWORK_PATH,
    inspect_checkpoints,
    network_phase_summary,
)


ROOT = Path(__file__).resolve().parents[1]


class B28CheckpointCompatibilityTest(unittest.TestCase):
    def test_repaired_s4_action_shape(self) -> None:
        summary = network_phase_summary(ROOT / NETWORK_PATH)
        self.assertEqual(len(summary), EXPECTED_AGENTS)
        self.assertTrue(
            all(
                item["controllable_green_phase_count"] == EXPECTED_ACTION_DIM
                for item in summary
            )
        )

    def test_all_b22_final_ppo_checkpoints_strictly_load(self) -> None:
        records, errors = inspect_checkpoints(ROOT)
        self.assertEqual(errors, [])
        self.assertEqual(len(records), 48)
        self.assertTrue(all(item["strict_load_ok"] for item in records))
        self.assertTrue(all(item["schema_ok"] for item in records))


if __name__ == "__main__":
    unittest.main()
