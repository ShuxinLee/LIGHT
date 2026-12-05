from pathlib import Path
import importlib.util
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "verify_dbh_safety_s3", ROOT / "scripts/verify_dbh_safety_s3.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class SafetyS3VerifierTests(unittest.TestCase):
    def test_hash_drift_identifies_removed_final_newline(self) -> None:
        path = ROOT / "outputs/behavior_signal_summary/dbh_safety_s3/v2/registration.json"
        expected = MODULE.digest_bytes(path.read_bytes() + b"\n")
        self.assertEqual(MODULE.classify_hash_drift(path, expected), "FINAL_NEWLINE_REMOVED_ONLY")

    def test_completed_seed_recomputes_recorded_result(self) -> None:
        result = MODULE.verify_seed(441)
        self.assertTrue(result["matches_recorded_result"])
        self.assertEqual(result["unique_collision_ids"], 0)
        self.assertFalse(result["safety_gate_pass"])
        self.assertFalse(result["policy_update_observed"])


if __name__ == "__main__":
    unittest.main()
