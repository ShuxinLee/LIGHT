from __future__ import annotations

import unittest

from scripts.analyze_h23_required_green_time_action_relevance import gate_from_rows


class H23ActionRelevanceAnalysisTest(unittest.TestCase):
    def _decision(self) -> dict:
        return {
            "integrity_passed": True,
            "safety_passed": True,
            "seed_dual_wins": 2,
            "queue": {"baseline_mean": 100, "candidate_mean": 97, "improvement_percent": 3, "paired_median_improvement_percent": 1},
            "delay": {"baseline_mean": 0.3, "candidate_mean": 0.29, "improvement_percent": 3.33, "paired_median_improvement_percent": 1},
        }

    def test_all_frozen_gates_pass(self) -> None:
        pairs = []
        for seed, candidate in ((1, 10), (2, 11), (3, 9)):
            pairs.extend({"simulator_seed": seed, "changed_intersections": 4, "baseline_throughput": 10, "candidate_throughput": candidate} for _ in range(5))
        seeds = [{}, {}, {}]
        self.assertTrue(gate_from_rows(self._decision(), pairs, seeds)["passed"])

    def test_action_coverage_failure_closes_direction(self) -> None:
        pairs = []
        changes = [4] * 9 + [0] * 6
        for index, changed in enumerate(changes):
            pairs.append({"simulator_seed": index // 5, "changed_intersections": changed, "baseline_throughput": 10, "candidate_throughput": 10})
        seeds = [{}, {}, {}]
        result = gate_from_rows(self._decision(), pairs, seeds)
        self.assertFalse(result["passed"])
        self.assertEqual(result["decision"], "FAIL_H23_CLOSE_REQUIRED_GREEN_TIME_FUSION")


if __name__ == "__main__":
    unittest.main()
