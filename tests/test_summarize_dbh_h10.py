from __future__ import annotations

import unittest

from scripts.summarize_dbh_h10 import (
    BASELINE_METHOD,
    CANDIDATE_METHOD,
    decision,
    paired_improvements,
    summarize_pressure_snapshots,
)


def metric_row(method, seed, queue, travel=100.0, delay=20.0, throughput=1000.0):
    return {
        "method": method,
        "seed": seed,
        "queue": queue,
        "travel_time": travel,
        "delay": delay,
        "throughput": throughput,
    }


def audit(method, *, good=True):
    candidate = method == CANDIDATE_METHOD
    return {
        "method": method,
        "harmful_error_count": 0 if good else 1,
        "h10_marker_present": True,
        "diagnostic_count": 2 if candidate else 0,
        "pressure_integrity_pass": True,
        "learned_residual_nonzero": True,
        "baseline_pressure_isolated": True,
        "final_episode_present": True,
        "final_metrics_present": True,
        "fixed_route_marker_present": True,
        "signal_only_marker_present": True,
    }


class H10PressureSummaryTest(unittest.TestCase):
    def test_latest_snapshot_per_intersection_is_used(self):
        rows = [
            {
                "intersection_id": "I0",
                "query_count": 1,
                "finite_query_count": 1,
                "nonconstant_query_count": 0,
                "preferred_phases": [0],
                "normalization": "per_intersection_max_abs_floor_1",
                "read_only": True,
            },
            {
                "intersection_id": "I0",
                "query_count": 3,
                "finite_query_count": 3,
                "nonconstant_query_count": 2,
                "preferred_phases": [0, 1],
                "normalization": "per_intersection_max_abs_floor_1",
                "read_only": True,
            },
        ]
        result = summarize_pressure_snapshots(rows)
        self.assertEqual(result["observed_intersections"], 1)
        self.assertEqual(result["nonconstant_intersections"], 1)
        self.assertEqual(result["preferred_phases"], [0, 1])
        self.assertTrue(result["finite"])


class H10FrozenDecisionTest(unittest.TestCase):
    def test_screen_passes_two_queue_wins_and_mechanism_gate(self):
        baseline = [metric_row(BASELINE_METHOD, seed, 100.0) for seed in (191, 192, 193)]
        candidate = [
            metric_row(CANDIDATE_METHOD, 191, 98.0),
            metric_row(CANDIDATE_METHOD, 192, 99.0),
            metric_row(CANDIDATE_METHOD, 193, 101.0),
        ]
        paired = paired_improvements(baseline + candidate)
        audits = [audit(BASELINE_METHOD) for _ in range(3)] + [audit(CANDIDATE_METHOD) for _ in range(3)]
        result = decision(paired, audits, "screen")
        self.assertEqual(result["queue_seed_wins"], 2)
        self.assertTrue(result["screening_gate_pass"])

    def test_confirmation_requires_ten_percent_mean_queue_gain(self):
        baseline = [metric_row(BASELINE_METHOD, seed, 100.0) for seed in (201, 202, 203)]
        candidate = [metric_row(CANDIDATE_METHOD, seed, 91.0) for seed in (201, 202, 203)]
        paired = paired_improvements(baseline + candidate)
        audits = [audit(BASELINE_METHOD) for _ in range(3)] + [audit(CANDIDATE_METHOD) for _ in range(3)]
        result = decision(paired, audits, "confirm")
        self.assertFalse(result["confirmation_gate_pass"])
        self.assertFalse(result["aspirational_10pct_queue_target_met"])

    def test_pressure_failure_blocks_screen(self):
        baseline = [metric_row(BASELINE_METHOD, seed, 100.0) for seed in (191, 192, 193)]
        candidate = [metric_row(CANDIDATE_METHOD, seed, 80.0) for seed in (191, 192, 193)]
        paired = paired_improvements(baseline + candidate)
        candidate_audits = [audit(CANDIDATE_METHOD) for _ in range(3)]
        candidate_audits[0]["pressure_integrity_pass"] = False
        result = decision(
            paired,
            [audit(BASELINE_METHOD) for _ in range(3)] + candidate_audits,
            "screen",
        )
        self.assertFalse(result["screening_gate_pass"])


if __name__ == "__main__":
    unittest.main()
