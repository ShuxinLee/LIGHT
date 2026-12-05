from __future__ import annotations

import unittest

from scripts.summarize_dbh_h8 import CANDIDATE_METHOD, screening_decision


def audit(method: str, valid: bool = True, fallback_exact: bool = True) -> dict[str, object]:
    return {
        "method": method,
        "h8_marker_present": valid,
        "diagnostic_count": 1 if valid else 0,
        "candidate_conditioning_nonzero": valid,
        "fallback_exact": fallback_exact,
        "explained_variance_finite": valid,
        "harmful_error_count": 0,
    }


def paired(queue_values: tuple[float, float, float]) -> list[dict[str, object]]:
    return [
        {
            "queue_win": value > 0.0,
            "queue_improvement_percent": value,
            "travel_time_improvement_percent": 0.0,
            "delay_improvement_percent": 0.0,
            "throughput_improvement_percent": 0.0,
        }
        for value in queue_values
    ]


class H8ScreeningDecisionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.valid_audits = [audit("Shared-PPO-LC") for _ in range(3)] + [
            audit(CANDIDATE_METHOD) for _ in range(3)
        ]

    def test_small_effect_can_pass_screening_with_two_wins(self) -> None:
        decision = screening_decision(paired((0.1, 0.2, -0.1)), self.valid_audits)
        self.assertEqual(decision["queue_seed_wins"], 2)
        self.assertTrue(decision["screening_gate_pass"])
        self.assertFalse(decision["aspirational_10pct_queue_target_met"])

    def test_rejects_one_queue_win(self) -> None:
        decision = screening_decision(paired((0.1, -0.2, -0.1)), self.valid_audits)
        self.assertFalse(decision["screening_gate_pass"])

    def test_rejects_missing_critic_diagnostics(self) -> None:
        audits = [audit("Shared-PPO-LC") for _ in range(3)] + [
            audit(CANDIDATE_METHOD, valid=False) for _ in range(3)
        ]
        decision = screening_decision(paired((1.0, 1.0, 1.0)), audits)
        self.assertFalse(decision["critic_diagnostics_pass"])
        self.assertFalse(decision["screening_gate_pass"])

    def test_rejects_fallback_leakage(self) -> None:
        audits = [audit("Shared-PPO-LC") for _ in range(3)] + [
            audit(CANDIDATE_METHOD, fallback_exact=False) for _ in range(3)
        ]
        decision = screening_decision(paired((1.0, 1.0, 1.0)), audits)
        self.assertFalse(decision["critic_diagnostics_pass"])
        self.assertFalse(decision["screening_gate_pass"])


if __name__ == "__main__":
    unittest.main()

