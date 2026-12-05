from __future__ import annotations

import unittest
from typing import Any
from scripts.analyze_h24_network_control import calculate_gates, gain


class AnalysisGateTests(unittest.TestCase):
    def inputs(self) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
        means = {
            "neutral_nmpc": {"queue": 10., "delay": .3, "travel_time": 100., "throughput": 1000.},
            "maxpressure": {"queue": 10., "delay": .3, "travel_time": 100., "throughput": 1000.},
            "behavior_nmpc": {"queue": 9., "delay": .27, "travel_time": 101., "throughput": 999.},
        }
        pairs = [{"comparison": "behavior_nmpc_vs_neutral_nmpc", "candidate": "behavior_nmpc",
            "dual_primary_win": True, "safety_pass": True} for _ in range(3)]
        return means, pairs

    def test_gain_direction_and_no_fabricated_zero_baseline(self) -> None:
        self.assertAlmostEqual(gain(10., 9.), 10.)
        self.assertAlmostEqual(gain(10., 11.), -10.)
        with self.assertRaises(ValueError):
            gain(0., 1.)

    def test_registered_positive_fixture(self) -> None:
        means, pairs = self.inputs()
        self.assertTrue(all(calculate_gates(means, pairs, True).values()))

    def test_single_extra_safety_event_blocks_promotion(self) -> None:
        means, pairs = self.inputs()
        pairs[2]["safety_pass"] = False
        self.assertFalse(all(calculate_gates(means, pairs, True).values()))

    def test_one_metric_or_tradeoff_cannot_pass(self) -> None:
        means, pairs = self.inputs()
        means["behavior_nmpc"]["queue"] = 10.1
        self.assertFalse(all(calculate_gates(means, pairs, True).values()))
        means["behavior_nmpc"]["queue"] = 9.
        means["behavior_nmpc"]["throughput"] = 970.
        self.assertFalse(all(calculate_gates(means, pairs, True).values()))


if __name__ == "__main__":
    unittest.main()
