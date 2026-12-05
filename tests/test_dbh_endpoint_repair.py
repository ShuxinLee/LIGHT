from __future__ import annotations

import unittest
from scripts.repair_dbh_final_test_endpoints import parse_final_test, average_ranks, mean_std, paired_gains

TRAIN = "step:3600/3600, queue:2, delay:1, throughput:100\nepisode:200/200, real avg travel time:200\n"
FINAL = "Final Travel Time is 190, mean rewards: -10, queue: 4, delay: 0.2, throughput: 101\n"


class FinalEndpointRepairTests(unittest.TestCase):
    def test_uses_final_test_not_final_training(self) -> None:
        result = parse_final_test(TRAIN + FINAL)
        self.assertEqual(result["queue"], 4)
        self.assertEqual(result["travel_time"], 190)
        self.assertEqual(result["final_test_line_number"], 3)

    def test_rejects_incomplete_multiple_and_early_final(self) -> None:
        for body in (TRAIN, FINAL, TRAIN + FINAL * 2, FINAL + TRAIN, TRAIN.replace("200/200", "199/200") + FINAL):
            with self.subTest(body=body), self.assertRaises(ValueError):
                parse_final_test(body)

    def test_rejects_harmful_and_invalid_physical_metrics(self) -> None:
        for suffix in ("Killed", "TypeError", "CUDA out of memory", "Traceback (most recent call last)"):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                parse_final_test(TRAIN + FINAL + suffix)
        with self.assertRaises(ValueError):
            parse_final_test(TRAIN + FINAL.replace("queue: 4", "queue: -4"))

    def test_rank_ties_and_metric_direction(self) -> None:
        self.assertEqual(average_ranks([1, 1, 3]), [1.5, 1.5, 3])
        self.assertEqual(average_ranks([100, 90, 80], higher=True), [1, 2, 3])

    def test_repeated_identical_values_require_explicit_caveat(self) -> None:
        body = (TRAIN + FINAL) * 2
        with self.assertRaises(ValueError):
            parse_final_test(body)
        result = parse_final_test(body, allow_identical_repeated=True)
        self.assertEqual(result["completed_record_count"], 2)
        self.assertEqual(result["execution_provenance_status"], "DUPLICATE_EXECUTION_RECORDS_REVIEW_REQUIRED")
        with self.assertRaises(ValueError):
            parse_final_test(TRAIN + FINAL + TRAIN + FINAL.replace("queue: 4", "queue: 3"), allow_identical_repeated=True)

    def test_pairing_not_aggregate_ratio(self) -> None:
        rows = []
        for seed, baseline in zip((42, 43, 44), (10, 20, 30)):
            for method, value in (("base", baseline), ("new", baseline - 2)):
                rows.append(dict(scenario_name="s", method=method, seed=seed,
                                 travel_time=value, queue=value, delay=value, throughput=value))
        _, summaries = paired_gains(rows, [("new", "base")])
        queue = next(r for r in summaries if r["metric"] == "queue")
        self.assertAlmostEqual(queue["improvement_mean_percent"], (20 + 10 + 20 / 3) / 3)
        self.assertEqual(queue["seed_wins"], 3)
        self.assertEqual(next(r for r in summaries if r["metric"] == "throughput")["seed_wins"], 0)

    def test_missing_or_duplicate_seed_fails(self) -> None:
        for seeds in ((42, 43), (42, 42, 44)):
            with self.assertRaises(ValueError):
                mean_std([dict(scenario_name="s", method="m", seed=s, travel_time=1, queue=1, delay=1, throughput=1) for s in seeds])


if __name__ == "__main__":
    unittest.main()
