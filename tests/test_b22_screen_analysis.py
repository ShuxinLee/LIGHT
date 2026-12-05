from __future__ import annotations

import unittest

from scripts.analyze_b22_baseline_screen import pareto_set, summarize


class B22ScreenAnalysisTests(unittest.TestCase):
    def test_sample_summary(self) -> None:
        mean, std = summarize([1.0, 2.0, 3.0])
        self.assertEqual(mean, 2.0)
        self.assertEqual(std, 1.0)

    def test_pareto_set_keeps_tradeoff(self) -> None:
        rows = [
            {"method": "a", "queue_mean": 1.0, "delay_mean": 2.0},
            {"method": "b", "queue_mean": 2.0, "delay_mean": 1.0},
            {"method": "c", "queue_mean": 3.0, "delay_mean": 3.0},
        ]
        self.assertEqual(pareto_set(rows), {"a", "b"})

    def test_pareto_set_handles_empty(self) -> None:
        self.assertEqual(pareto_set([]), set())


if __name__ == "__main__":
    unittest.main()
