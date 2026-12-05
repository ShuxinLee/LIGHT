from __future__ import annotations

import json
import unittest

from scripts.summarize_dbh_h14 import (
    BASELINE_METHOD,
    CANDIDATE_METHOD,
    HARMFUL_RE,
    decision,
    memory_snapshots,
    parse_diagnostics,
    summarize_memory,
)


def audit(method: str) -> dict:
    candidate = method == CANDIDATE_METHOD
    return {
        "method": method,
        "h14_marker_present": True,
        "diagnostic_count": 1 if candidate else 0,
        "memory_integrity_pass": True,
        "learned_recurrent_path_nonzero": True,
        "baseline_recurrent_isolated": True,
        "final_episode_present": True,
        "final_metrics_present": True,
        "fixed_route_marker_present": True,
        "signal_only_marker_present": True,
        "harmful_error_count": 0,
    }


class H14DiagnosticParserTests(unittest.TestCase):
    def test_memory_snapshot_summary(self) -> None:
        lines = []
        for index in range(16):
            payload = {
                "intersection_id": f"I{index}", "query_count": 10,
                "finite_query_count": 10, "nonconstant_query_count": 9,
                "reset_count": 1, "hidden_width": 32, "sequence_length": 16,
                "causal_local_history_only": True, "per_intersection_hidden": True,
                "cross_intersection_carryover": False, "cross_episode_carryover": False,
                "read_only_observation": True,
            }
            lines.append("[RecurrentMemoryH14] " + json.dumps(payload))
        summary = summarize_memory(memory_snapshots("\n".join(lines)))
        self.assertEqual(summary["unique_intersections"], 16)
        self.assertTrue(summary["finite_all"])
        self.assertTrue(summary["nonconstant_all"])
        self.assertTrue(summary["no_cross_all"])

    def test_diagnostic_parser_and_safe_harmful_regex(self) -> None:
        text = (
            "[SharedRecurrentPPOH14Diagnostic] update=1 actor_residual_norm=0.1 "
            "critic_residual_norm=0.2 actor_logit_shift_abs_mean=0.01 "
            "critic_value_shift_abs_mean=0.02 rollout_hidden_consistency_max_abs=0.0 "
            "sequence_max_observed=16 sequence_limit=16 no_cross_episode=True "
            "no_cross_intersection=True observed_intersections=16 "
            "nonconstant_intersections=16 finite_intersections=16"
        )
        rows = parse_diagnostics(text)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["no_cross_episode"])
        self.assertEqual(HARMFUL_RE.findall(text), [])


class H14FrozenDecisionTests(unittest.TestCase):
    def test_screen_passes_only_frozen_gate(self) -> None:
        paired = []
        for seed, queue in zip((271, 272, 273), (1.0, 0.5, -0.1)):
            paired.append({
                "seed": seed, "queue_win": queue > 0,
                "queue_improvement_percent": queue,
                "travel_time_improvement_percent": 0.0,
                "delay_improvement_percent": 0.0,
                "throughput_improvement_percent": 0.0,
            })
        audits = [audit(BASELINE_METHOD) for _ in range(3)] + [audit(CANDIDATE_METHOD) for _ in range(3)]
        result = decision(paired, audits, "screen")
        self.assertTrue(result["decision_pass"])
        self.assertFalse(result["aspirational_10pct_queue_target_met"])

    def test_confirmation_requires_ten_percent_queue_mean(self) -> None:
        paired = []
        for seed in (281, 282, 283):
            paired.append({
                "seed": seed, "queue_win": True,
                "queue_improvement_percent": 9.9,
                "travel_time_improvement_percent": 0.0,
                "delay_improvement_percent": 0.0,
                "throughput_improvement_percent": 0.0,
            })
        audits = [audit(BASELINE_METHOD) for _ in range(3)] + [audit(CANDIDATE_METHOD) for _ in range(3)]
        self.assertFalse(decision(paired, audits, "confirm")["decision_pass"])


if __name__ == "__main__":
    unittest.main()
