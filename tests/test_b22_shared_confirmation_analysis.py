from __future__ import annotations

import unittest

from scripts.analyze_b22_shared_confirmation import evaluate_confirmation, lower_improvement


class B22SharedConfirmationAnalysisTests(unittest.TestCase):
    def test_lower_improvement(self) -> None:
        self.assertAlmostEqual(lower_improvement(10.0, 8.0), 20.0)

    def test_all_registered_gates_confirm(self) -> None:
        result = evaluate_confirmation(
            {"queue": 10.0, "delay": 0.4, "travel_time": 400.0, "throughput": 9000.0},
            {"queue": 8.0, "delay": 0.35, "travel_time": 402.0, "throughput": 8950.0},
            paired_queue_wins=3,
            paired_delay_wins=2,
            shared_safety_count=3,
        )
        self.assertTrue(result["strongest_baseline_confirmed"])
        self.assertTrue(result["meets_dual_ten_percent_efficacy_target"])

    def test_safety_failure_blocks_confirmation(self) -> None:
        result = evaluate_confirmation(
            {"queue": 10.0, "delay": 0.4, "travel_time": 400.0, "throughput": 9000.0},
            {"queue": 8.0, "delay": 0.35, "travel_time": 399.0, "throughput": 9050.0},
            paired_queue_wins=3,
            paired_delay_wins=3,
            shared_safety_count=2,
        )
        self.assertFalse(result["strongest_baseline_confirmed"])

    def test_dual_ten_percent_is_reported_not_forced_into_confirmation_gate(self) -> None:
        result = evaluate_confirmation(
            {"queue": 10.0, "delay": 0.4, "travel_time": 400.0, "throughput": 9000.0},
            {"queue": 9.2, "delay": 0.38, "travel_time": 400.0, "throughput": 9000.0},
            paired_queue_wins=2,
            paired_delay_wins=2,
            shared_safety_count=3,
        )
        self.assertTrue(result["strongest_baseline_confirmed"])
        self.assertFalse(result["meets_dual_ten_percent_efficacy_target"])


if __name__ == "__main__":
    unittest.main()
