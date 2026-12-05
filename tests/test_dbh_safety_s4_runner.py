from pathlib import Path
import importlib.util
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_dbh_safety_s4", ROOT / "scripts/run_dbh_safety_s4.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class SafetyS4RunnerTests(unittest.TestCase):
    def test_all_source_checkpoint_sets_are_complete(self) -> None:
        for seed in MODULE.SEEDS:
            self.assertEqual(len(MODULE.checkpoint_manifest(seed)), 16)

    def test_target_outputs_are_isolated(self) -> None:
        for seed in MODULE.SEEDS:
            self.assertNotEqual(MODULE.source_model_dir(seed), MODULE.target_output(seed) / "model")


if __name__ == "__main__":
    unittest.main()
