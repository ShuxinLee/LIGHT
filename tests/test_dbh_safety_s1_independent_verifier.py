import json
from pathlib import Path
import tempfile
import unittest

from scripts.verify_dbh_safety_s1 import replay_trace


class SafetyS1IndependentVerifierTests(unittest.TestCase):
    def test_replay_distinguishes_yellow_from_all_stop(self) -> None:
        rows = [
            {"engine_signal_states": ["GGrr"], "collision_ids": [], "teleport_start_ids": []},
            {"engine_signal_states": ["yyrr"], "collision_ids": ["v1"], "teleport_start_ids": []},
            {"engine_signal_states": ["yyrr"], "collision_ids": ["v1"], "teleport_start_ids": ["v1"]},
            {"engine_signal_states": ["rrrr"], "collision_ids": [], "teleport_start_ids": []},
            {"engine_signal_states": ["rrGG"], "collision_ids": [], "teleport_start_ids": []},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            result = replay_trace(path, 0.5)
        self.assertEqual(result["yellow_runs"], 1)
        self.assertEqual(result["yellow_duration_min"], 1.0)
        self.assertEqual(result["unique_collision_ids"], 1)
        self.assertEqual(result["collision_event_steps"], 2)
        self.assertEqual(result["unique_teleport_ids"], 1)
        self.assertEqual(result["all_stop_signal_steps"], 1)
        self.assertEqual(result["direct_green_to_different_green_violations"], 0)


if __name__ == "__main__":
    unittest.main()
