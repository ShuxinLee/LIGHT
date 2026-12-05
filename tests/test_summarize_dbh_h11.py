from __future__ import annotations

import json
import unittest

from scripts.summarize_dbh_h11 import (
    BASELINE_METHOD,
    CANDIDATE_METHOD,
    decision,
    paired_improvements,
    summarize_temporal_snapshots,
    temporal_snapshots,
)


def metric_row(method: str, seed: int, queue: float) -> dict[str, float | int | str]:
    return {
        "method": method,
        "seed": seed,
        "travel_time": 100.0,
        "queue": queue,
        "delay": 50.0,
        "throughput": 1000.0,
    }


def audit(method: str, mechanism_pass: bool = True) -> dict[str, object]:
    candidate = method == CANDIDATE_METHOD
    return {
        "method": method,
        "h11_marker_present": True,
        "diagnostic_count": 1 if candidate else 0,
        "temporal_integrity_pass": mechanism_pass if candidate else True,
        "learned_temporal_columns_nonzero": mechanism_pass if candidate else True,
        "baseline_temporal_isolated": True,
        "final_episode_present": True,
        "final_metrics_present": True,
        "fixed_route_marker_present": True,
        "signal_only_marker_present": True,
        "harmful_error_count": 0,
    }


class H11SnapshotSummaryTest(unittest.TestCase):
    def test_latest_snapshot_per_intersection_is_used(self) -> None:
        lines = []
        for query_count in (1, 10):
            lines.append(
                "[TemporalDeltaH11] "
                + json.dumps(
                    {
                        "intersection_id": "I0",
                        "query_count": query_count,
                        "finite_query_count": query_count,
                        "nonconstant_query_count": query_count - 1,
                        "positive_query_count": query_count - 1,
                        "negative_query_count": query_count - 1,
                        "delta_scale": 20.0,
                        "delta_clip": [-1.0, 1.0],
                        "source": "causal_action_time_lane_count_observation",
                        "read_only": True,
                    }
                )
            )
        summary = summarize_temporal_snapshots(temporal_snapshots("\n".join(lines)))
        self.assertEqual(summary["snapshot_count"], 2)
        self.assertEqual(summary["observed_intersections"], 1)
        self.assertEqual(summary["nonconstant_intersections"], 1)
        self.assertEqual(summary["positive_intersections"], 1)
        self.assertEqual(summary["negative_intersections"], 1)
        self.assertTrue(summary["finite"])
        self.assertTrue(summary["scale_valid"])
        self.assertTrue(summary["clip_valid"])
        self.assertTrue(summary["source_valid"])
        self.assertTrue(summary["read_only"])


class H11FrozenDecisionTest(unittest.TestCase):
    def paired(self, candidate_queues: list[float]):
        by_seed = [
            metric_row(BASELINE_METHOD, seed, 100.0) for seed in (211, 212, 213)
        ] + [
            metric_row(CANDIDATE_METHOD, seed, queue)
            for seed, queue in zip((211, 212, 213), candidate_queues)
        ]
        return paired_improvements(by_seed)

    def valid_audits(self):
        return [audit(BASELINE_METHOD) for _ in range(3)] + [
            audit(CANDIDATE_METHOD) for _ in range(3)
        ]

    def test_screen_passes_only_with_two_queue_wins_and_all_gates(self) -> None:
        result = decision(self.paired([98.0, 99.0, 101.0]), self.valid_audits(), "screen")
        self.assertEqual(result["queue_seed_wins"], 2)
        self.assertTrue(result["screening_gate_pass"])
        self.assertTrue(result["decision_pass"])

    def test_screen_rejects_one_queue_win(self) -> None:
        result = decision(self.paired([98.0, 101.0, 102.0]), self.valid_audits(), "screen")
        self.assertEqual(result["queue_seed_wins"], 1)
        self.assertFalse(result["decision_pass"])

    def test_screen_rejects_inactive_temporal_columns(self) -> None:
        audits = [audit(BASELINE_METHOD) for _ in range(3)] + [
            audit(CANDIDATE_METHOD, mechanism_pass=index != 0)
            for index in range(3)
        ]
        result = decision(self.paired([98.0, 98.0, 98.0]), audits, "screen")
        self.assertFalse(result["mechanism_diagnostics_pass"])
        self.assertFalse(result["decision_pass"])

    def test_confirmation_requires_ten_percent_mean_queue_gain(self) -> None:
        below = decision(self.paired([91.0, 91.0, 91.0]), self.valid_audits(), "confirm")
        at_target = decision(self.paired([90.0, 90.0, 90.0]), self.valid_audits(), "confirm")
        self.assertFalse(below["confirmation_gate_pass"])
        self.assertTrue(at_target["confirmation_gate_pass"])


if __name__ == "__main__":
    unittest.main()

