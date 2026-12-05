from __future__ import annotations

import unittest

from scripts.analyze_b23_expanded_baseline_screen import (
    evaluate_candidate,
    lower_improvement,
    pareto_set,
    summarize,
)


def summary(**overrides: float | int) -> dict[str, float | int]:
    base: dict[str, float | int] = {
        "queue_mean": 10.0,
        "delay_mean": 0.4,
        "travel_time_mean": 400.0,
        "throughput_mean": 9000.0,
        "engineering_pass_count": 3,
        "final_test_teleports_total": 6,
    }
    base.update(overrides)
    return base


class B23ScreenAnalysisTests(unittest.TestCase):
    def test_summary_and_lower_improvement(self) -> None:
        self.assertEqual(summarize([1.0, 2.0, 3.0]), (2.0, 1.0))
        self.assertAlmostEqual(lower_improvement(10.0, 8.0), 20.0)

    def test_candidate_advances_only_when_all_gates_pass(self) -> None:
        result = evaluate_candidate(
            summary(),
            summary(queue_mean=8.9, delay_mean=0.35, travel_time_mean=402.0,
                    throughput_mean=8950.0, final_test_teleports_total=5),
            queue_wins=2,
            delay_wins=3,
        )
        self.assertTrue(result["advances"])
        self.assertTrue(result["meets_dual_ten_percent_target"])

    def test_teleport_cost_blocks_candidate(self) -> None:
        result = evaluate_candidate(
            summary(),
            summary(queue_mean=8.0, delay_mean=0.3, final_test_teleports_total=7),
            queue_wins=3,
            delay_wins=3,
        )
        self.assertFalse(result["advances"])

    def test_dual_ten_percent_is_reported_not_forced(self) -> None:
        result = evaluate_candidate(
            summary(),
            summary(queue_mean=9.5, delay_mean=0.38, final_test_teleports_total=5),
            queue_wins=2,
            delay_wins=2,
        )
        self.assertTrue(result["advances"])
        self.assertFalse(result["meets_dual_ten_percent_target"])

    def test_pareto_set_preserves_tradeoff(self) -> None:
        rows = [
            {"method": "a", "queue_mean": 1.0, "delay_mean": 2.0},
            {"method": "b", "queue_mean": 2.0, "delay_mean": 1.0},
            {"method": "c", "queue_mean": 3.0, "delay_mean": 3.0},
        ]
        self.assertEqual(pareto_set(rows), {"a", "b"})


if __name__ == "__main__":
    unittest.main()
