from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from scripts.run_b22_checkpoint_diagnostic_replay import parse_warnings, step_signature


class B22CheckpointReplayTests(unittest.TestCase):
    def test_warning_parser(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            path.write_text("Warning: Teleporting vehicle 'v1'; waited too long (jam), lane='E1_0'\n")
            rows = parse_warnings(path)
            self.assertEqual(rows[0]["vehicle_id"], "v1")
            self.assertIn("jam", rows[0]["reason_text"])

    def test_step_signature(self) -> None:
        line = (
            '{"signal_safety":{"teleport_start_ids":["v1"],"collision_ids":[],'
            '"signal_phase_indices":[0,1]},"signal_phase_indices":[0,1]}\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.jsonl"
            path.write_text(line)
            result = step_signature(path)
            self.assertEqual(result["records"], 1)
            self.assertEqual(result["teleport_starts"], 1)
            self.assertEqual(result["collisions"], 0)


if __name__ == "__main__":
    unittest.main()
