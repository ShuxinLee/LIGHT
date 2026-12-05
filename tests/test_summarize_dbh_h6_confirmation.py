from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.summarize_dbh_h6_confirmation import (
    augment_confirmation_integrity,
    confirmation_decision,
)


def audit(method: str, valid: bool = True) -> dict[str, object]:
    return {
        "method": method,
        "h6_marker_present": valid,
        "diagnostic_count": 1 if valid else 0,
        "candidate_conditioning_nonzero": valid,
        "harmful_error_count": 0,
    }


class H6ConfirmationDecisionTests(unittest.TestCase):
    def test_requires_all_frozen_rules(self) -> None:
        paired = [
            {
                "queue_win": True,
                "queue_improvement_percent": value,
                "travel_time_improvement_percent": 0.2,
                "delay_improvement_percent": 0.1,
                "throughput_improvement_percent": 0.0,
            }
            for value in (9.0, 10.0, 11.0)
        ]
        audits = [audit("Shared-PPO-LC") for _ in range(3)] + [
            audit("Shared-DBH-FiLM-PPO") for _ in range(3)
        ]
        decision = confirmation_decision(paired, audits)
        self.assertTrue(decision["queue_target_pass"])
        self.assertTrue(decision["paired_win_rule_pass"])
        self.assertTrue(decision["guardrails_pass"])
        self.assertTrue(decision["behavior_diagnostics_pass"])
        self.assertTrue(decision["confirmation_success"])

    def test_rejects_small_mean_queue_gain(self) -> None:
        paired = [
            {
                "queue_win": True,
                "queue_improvement_percent": value,
                "travel_time_improvement_percent": 0.0,
                "delay_improvement_percent": 0.0,
                "throughput_improvement_percent": 0.0,
            }
            for value in (1.0, 2.0, 3.0)
        ]
        audits = [audit("Shared-PPO-LC") for _ in range(3)] + [
            audit("Shared-DBH-FiLM-PPO") for _ in range(3)
        ]
        decision = confirmation_decision(paired, audits)
        self.assertFalse(decision["queue_target_pass"])
        self.assertFalse(decision["confirmation_success"])

    def test_rejects_missing_behavior_diagnostics(self) -> None:
        paired = [
            {
                "queue_win": True,
                "queue_improvement_percent": 12.0,
                "travel_time_improvement_percent": 0.0,
                "delay_improvement_percent": 0.0,
                "throughput_improvement_percent": 0.0,
            }
            for _ in range(3)
        ]
        audits = [audit("Shared-PPO-LC") for _ in range(3)] + [
            audit("Shared-DBH-FiLM-PPO", valid=False) for _ in range(3)
        ]
        decision = confirmation_decision(paired, audits)
        self.assertFalse(decision["behavior_diagnostics_pass"])
        self.assertFalse(decision["confirmation_success"])

    def test_confirmation_integrity_uses_episode_200_marker(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            log_path = root / "run.log"
            log_path.write_text(
                "episode:200/200\nFinal Travel Time is 1.0\n", encoding="utf-8"
            )
            status_rows = [
                {
                    "run_name": "run",
                    "status": "COMPLETED",
                    "last_episode": "200",
                    "exit_code": "0",
                    "log_path": "run.log",
                }
            ]
            audits = [
                {
                    "run_name": "run",
                    "episode_50_present": False,
                    "final_metrics_present": True,
                }
            ]
            result = augment_confirmation_integrity(root, status_rows, audits)
            self.assertNotIn("episode_50_present", result[0])
            self.assertTrue(result[0]["episode_200_present"])
            self.assertTrue(result[0]["completion_integrity_pass"])


if __name__ == "__main__":
    unittest.main()
