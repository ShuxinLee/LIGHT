import unittest

from scripts.summarize_dbh_redesign_v2 import (
    improvement_percent,
    paired_improvements,
    parse_final_metrics,
    screening_decisions,
)


class DBHRedesignSummaryTest(unittest.TestCase):
    def test_parse_final_metrics_uses_last_final_line(self) -> None:
        text = "\n".join(
            [
                "Final Travel Time is 400, mean rewards: -30, queue: 15, delay: 0.4, throughput: 8000",
                "Final Travel Time is 350.5, mean rewards: -20.2, queue: 9.5, delay: 0.3, throughput: 8800, emv_tt:NA",
            ]
        )
        result = parse_final_metrics(text)
        self.assertEqual(result["travel_time"], 350.5)
        self.assertEqual(result["queue"], 9.5)
        self.assertEqual(result["throughput"], 8800.0)

    def test_metric_directions_are_frozen(self) -> None:
        self.assertAlmostEqual(improvement_percent("queue", 10.0, 9.0), 10.0)
        self.assertAlmostEqual(improvement_percent("travel_time", 100.0, 90.0), 10.0)
        self.assertAlmostEqual(improvement_percent("throughput", 100.0, 110.0), 10.0)

    def test_candidate_gate_uses_all_three_paired_seeds_and_guardrails(self) -> None:
        by_seed = []
        for seed, base_queue, candidate_queue in [(51, 10.0, 8.8), (52, 12.0, 10.7), (53, 11.0, 11.2)]:
            by_seed.extend(
                [
                    {
                        "method": "PPO-LC",
                        "seed": seed,
                        "queue": base_queue,
                        "travel_time": 350.0,
                        "delay": 0.30,
                        "throughput": 8800.0,
                    },
                    {
                        "method": "Candidate",
                        "seed": seed,
                        "queue": candidate_queue,
                        "travel_time": 351.0,
                        "delay": 0.302,
                        "throughput": 8790.0,
                    },
                ]
            )
        paired = paired_improvements(by_seed)
        decision = screening_decisions(paired)[0]
        self.assertEqual(decision["queue_seed_wins"], 2)
        self.assertTrue(decision["guardrails_pass"])
        self.assertTrue(decision["screening_gate_pass"])

    def test_large_travel_time_degradation_rejects_candidate(self) -> None:
        paired = [
            {
                "method": "Candidate",
                "seed": seed,
                "queue_win": True,
                "queue_improvement_percent": 12.0,
                "travel_time_improvement_percent": -2.0,
                "delay_improvement_percent": 0.0,
                "throughput_improvement_percent": 0.0,
            }
            for seed in (51, 52, 53)
        ]
        decision = screening_decisions(paired)[0]
        self.assertFalse(decision["guardrails_pass"])
        self.assertFalse(decision["screening_gate_pass"])


if __name__ == "__main__":
    unittest.main()
