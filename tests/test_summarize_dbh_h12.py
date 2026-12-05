from __future__ import annotations

import json
import unittest

from scripts.summarize_dbh_h12 import (
    BASELINE_METHOD,
    CANDIDATE_METHOD,
    decision,
    global_context_snapshots,
    paired_improvements,
    summarize_global_context_snapshots,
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
        "h12_marker_present": True,
        "diagnostic_count": 1 if candidate else 0,
        "global_context_integrity_pass": mechanism_pass if candidate else True,
        "actor_local_only_pass": mechanism_pass if candidate else True,
        "learned_global_columns_nonzero": mechanism_pass if candidate else True,
        "baseline_global_context_isolated": True,
        "final_episode_present": True,
        "final_metrics_present": True,
        "fixed_route_marker_present": True,
        "signal_only_marker_present": True,
        "harmful_error_count": 0,
    }


class H12GlobalContextSummaryTest(unittest.TestCase):
    def test_valid_snapshot_is_synchronized_and_actor_local_only(self) -> None:
        payload = {
            "update": 1,
            "linked_intersections": 16,
            "rollout_length": 16,
            "feature_dim": 16,
            "finite": True,
            "nonconstant": True,
            "temporal_std_mean": 0.2,
            "aggregation": "synchronized_elementwise_mean",
            "actor_global_context": False,
            "critic_global_context": True,
            "read_only": True,
        }
        text = "[GlobalContextH12] " + json.dumps(payload)
        summary = summarize_global_context_snapshots(global_context_snapshots(text))
        self.assertEqual(summary["snapshot_count"], 1)
        self.assertEqual(summary["linked_intersections_min"], 16)
        self.assertTrue(summary["finite"])
        self.assertTrue(summary["nonconstant"])
        self.assertTrue(summary["aggregation_valid"])
        self.assertTrue(summary["actor_local_only"])
        self.assertTrue(summary["critic_global_context"])


class H12FrozenDecisionTest(unittest.TestCase):
    def paired(self, candidate_queues: list[float]):
        by_seed = [
            metric_row(BASELINE_METHOD, seed, 100.0) for seed in (231, 232, 233)
        ] + [
            metric_row(CANDIDATE_METHOD, seed, queue)
            for seed, queue in zip((231, 232, 233), candidate_queues)
        ]
        return paired_improvements(by_seed)

    def valid_audits(self):
        return [audit(BASELINE_METHOD) for _ in range(3)] + [
            audit(CANDIDATE_METHOD) for _ in range(3)
        ]

    def test_screen_requires_two_queue_wins_and_all_gates(self) -> None:
        passed = decision(
            self.paired([98.0, 99.0, 101.0]), self.valid_audits(), "screen"
        )
        failed = decision(
            self.paired([98.0, 101.0, 102.0]), self.valid_audits(), "screen"
        )
        self.assertTrue(passed["decision_pass"])
        self.assertFalse(failed["decision_pass"])

    def test_screen_rejects_inactive_global_columns(self) -> None:
        audits = [audit(BASELINE_METHOD) for _ in range(3)] + [
            audit(CANDIDATE_METHOD, mechanism_pass=index != 0)
            for index in range(3)
        ]
        result = decision(self.paired([98.0, 98.0, 98.0]), audits, "screen")
        self.assertFalse(result["mechanism_diagnostics_pass"])
        self.assertFalse(result["decision_pass"])

    def test_confirmation_requires_ten_percent_mean_queue_gain(self) -> None:
        below = decision(
            self.paired([91.0, 91.0, 91.0]), self.valid_audits(), "confirm"
        )
        at_target = decision(
            self.paired([90.0, 90.0, 90.0]), self.valid_audits(), "confirm"
        )
        self.assertFalse(below["confirmation_gate_pass"])
        self.assertTrue(at_target["confirmation_gate_pass"])


if __name__ == "__main__":
    unittest.main()
