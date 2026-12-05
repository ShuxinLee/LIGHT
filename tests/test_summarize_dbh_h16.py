from __future__ import annotations

import json
import unittest

from scripts.summarize_dbh_h16 import (
    BASELINE_METHOD,
    CANDIDATE_METHOD,
    HARMFUL_RE,
    decision,
    head_snapshots,
    parse_diagnostics,
    summarize_heads,
)


def audit(method: str) -> dict:
    candidate = method == CANDIDATE_METHOD
    return {
        "method": method,
        "h16_marker_present": True,
        "diagnostic_count": 1 if candidate else 0,
        "head_integrity_pass": True,
        "baseline_head_isolated": True,
        "final_episode_present": True,
        "final_metrics_present": True,
        "fixed_route_marker_present": True,
        "signal_only_marker_present": True,
        "harmful_error_count": 0,
    }


class H16DiagnosticParserTests(unittest.TestCase):
    def test_head_snapshot_summary(self) -> None:
        lines = []
        for index in range(16):
            payload = {
                "update": 1,
                "intersection_id": f"I{index}",
                "intersection_rank": index,
                "head_parameter_delta_norm": 0.1,
                "value_mean": float(index),
                "routing_consistency_error": 0,
                "finite": True,
                "shared_actor": True,
                "shared_critic_trunk": True,
                "local_scalar_critic_head": True,
                "read_only_observation": True,
                "behavior_input": False,
            }
            lines.append("[LocalCriticHeadH16] " + json.dumps(payload))
        summary = summarize_heads(head_snapshots("\n".join(lines)))
        self.assertEqual(summary["unique_intersections"], 16)
        self.assertTrue(summary["heads_learned_all"])
        self.assertTrue(summary["routing_consistent_all"])

    def test_diagnostic_parser_and_safe_harmful_regex(self) -> None:
        text = (
            "[SharedLocalCriticHeadsPPOH16Diagnostic] update=1 "
            "head_parameter_delta_min=0.1 head_parameter_delta_mean=0.2 "
            "head_divergence_mean=0.03 value_across_intersection_std=0.04 "
            "routing_consistency_max_abs=0 linked_intersections=16 "
            "distinct_critic_heads=16 finite_intersections=16 "
            "shared_actor=True shared_critic_trunk=True behavior_input=False"
        )
        rows = parse_diagnostics(text)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["distinct"], 16)
        self.assertFalse(rows[0]["behavior"])
        self.assertEqual(HARMFUL_RE.findall(text), [])


class H16FrozenDecisionTests(unittest.TestCase):
    def test_screen_passes_only_frozen_gate(self) -> None:
        paired = []
        for seed, queue in zip((311, 312, 313), (1.0, 0.5, -0.1)):
            paired.append(
                {
                    "seed": seed,
                    "queue_win": queue > 0,
                    "queue_improvement_percent": queue,
                    "travel_time_improvement_percent": 0.0,
                    "delay_improvement_percent": 0.0,
                    "throughput_improvement_percent": 0.0,
                }
            )
        audits = [audit(BASELINE_METHOD) for _ in range(3)] + [
            audit(CANDIDATE_METHOD) for _ in range(3)
        ]
        result = decision(paired, audits, "screen")
        self.assertTrue(result["decision_pass"])
        self.assertFalse(result["aspirational_10pct_queue_target_met"])

    def test_confirmation_requires_ten_percent_queue_mean(self) -> None:
        paired = []
        for seed in (321, 322, 323):
            paired.append(
                {
                    "seed": seed,
                    "queue_win": True,
                    "queue_improvement_percent": 9.9,
                    "travel_time_improvement_percent": 0.0,
                    "delay_improvement_percent": 0.0,
                    "throughput_improvement_percent": 0.0,
                }
            )
        audits = [audit(BASELINE_METHOD) for _ in range(3)] + [
            audit(CANDIDATE_METHOD) for _ in range(3)
        ]
        self.assertFalse(decision(paired, audits, "confirm")["decision_pass"])


if __name__ == "__main__":
    unittest.main()
