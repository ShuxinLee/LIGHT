from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_b28_network_coordinated_behavior_prior import improvement, signal_integrity
from scripts.run_b28_network_coordinated_behavior_prior import (
    DECISION_TIMES,
    SIMULATOR_SEEDS,
    choose_actions,
    frozen_specs,
)


class B28CounterfactualRunnerTest(unittest.TestCase):
    def test_frozen_matrix_is_exactly_thirty_unique_branches(self) -> None:
        specs = frozen_specs()
        self.assertEqual(len(specs), 30)
        self.assertEqual(len({item["run_name"] for item in specs}), 30)
        self.assertEqual({item["simulator_seed"] for item in specs}, set(SIMULATOR_SEEDS))
        self.assertEqual({item["decision_time"] for item in specs}, set(DECISION_TIMES))
        self.assertEqual({item["branch"] for item in specs}, {"baseline", "candidate"})

    def test_action_selection_uses_frozen_coefficient_and_lowest_tie(self) -> None:
        baseline, candidate, adjusted = choose_actions([1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        self.assertEqual(baseline, 0)
        self.assertEqual(candidate, 1)
        self.assertEqual(adjusted, [1.0, 1.25, 0.0, 0.0])

    def test_improvement_direction(self) -> None:
        self.assertAlmostEqual(improvement(10.0, 9.0), 10.0)
        self.assertAlmostEqual(improvement(10.0, 11.0), -10.0)

    def test_signal_integrity_detects_valid_three_second_yellow(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "series.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["time", "signal_states"])
                writer.writeheader()
                states = ["Grrr"] + ["yrrr"] * 6 + ["rGrr"] * 2
                for index, state in enumerate(states):
                    writer.writerow({"time": (index + 1) * 0.5, "signal_states": f'["{state}"]'})
            result = signal_integrity(path)
            self.assertEqual(result["direct_green_changes"], 0)
            self.assertEqual(result["completed_yellow_lengths"], [6])
            self.assertTrue(result["yellow_duration_ok"])


if __name__ == "__main__":
    unittest.main()
