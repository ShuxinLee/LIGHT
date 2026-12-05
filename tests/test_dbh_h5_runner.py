import tempfile
import unittest
from pathlib import Path

from scripts.run_dbh_redesign_v2_jobs import scan_errors


class AttemptScopedErrorScanTest(unittest.TestCase):
    def test_old_failed_attempt_does_not_poison_h5_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            log.write_text(
                "Traceback: old failure\n"
                "[DBHH5Runner] ===== new attempt =====\n"
                "Final Travel Time is 1, mean rewards: 0, queue: 1, delay: 1, throughput: 1\n",
                encoding="utf-8",
            )
            self.assertEqual(scan_errors(log), "")

    def test_current_h5_attempt_error_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            log.write_text(
                "[DBHH5Runner] ===== new attempt =====\nTraceback: current failure\n",
                encoding="utf-8",
            )
            self.assertEqual(scan_errors(log), "traceback")


if __name__ == "__main__":
    unittest.main()
