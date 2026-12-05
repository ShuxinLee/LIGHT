from pathlib import Path
import importlib.util
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("verify_dbh_safety_s4", ROOT / "scripts/verify_dbh_safety_s4.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class SafetyS4VerifierTests(unittest.TestCase):
    def test_seed_321_passes_independent_replay(self) -> None:
        result = MODULE.verify_seed(321)
        self.assertTrue(result["matches_recorded_result"])
        self.assertTrue(result["copied_checkpoints_match"])
        self.assertTrue(result["gate_pass"])


if __name__ == "__main__":
    unittest.main()
