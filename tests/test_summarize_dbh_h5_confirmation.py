import unittest

from scripts.summarize_dbh_h5_confirmation import confirmation_decisions


def paired_rows(queue_values, travel_values=None, delay_values=None, throughput_values=None):
    travel_values = travel_values or [0.0, 0.0, 0.0]
    delay_values = delay_values or [0.0, 0.0, 0.0]
    throughput_values = throughput_values or [0.0, 0.0, 0.0]
    return [
        {
            "method": "DBH-LC-FiLM-PPO",
            "seed": seed,
            "queue_improvement_percent": queue_values[index],
            "travel_time_improvement_percent": travel_values[index],
            "delay_improvement_percent": delay_values[index],
            "throughput_improvement_percent": throughput_values[index],
            "queue_win": queue_values[index] > 0.0,
        }
        for index, seed in enumerate((81, 82, 83))
    ]


class H5ConfirmationDecisionTest(unittest.TestCase):
    def test_success_requires_mean_target_and_two_seed_wins(self) -> None:
        decision = confirmation_decisions(paired_rows([12.0, 11.0, 8.0]))[0]
        self.assertTrue(decision["mean_queue_target_pass"])
        self.assertTrue(decision["confirmation_success"])

    def test_two_seed_wins_do_not_override_negative_mean(self) -> None:
        decision = confirmation_decisions(paired_rows([4.0, 1.0, -35.0]))[0]
        self.assertFalse(decision["mean_queue_target_pass"])
        self.assertFalse(decision["confirmation_success"])

    def test_guardrail_failure_rejects_candidate(self) -> None:
        decision = confirmation_decisions(
            paired_rows([12.0, 11.0, 10.0], travel_values=[-2.0, -2.0, -2.0])
        )[0]
        self.assertFalse(decision["guardrails_pass"])
        self.assertFalse(decision["confirmation_success"])


if __name__ == "__main__":
    unittest.main()
