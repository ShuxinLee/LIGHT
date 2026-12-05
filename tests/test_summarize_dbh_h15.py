from __future__ import annotations

import json
import unittest

from scripts.summarize_dbh_h15 import (
    BASELINE_METHOD,
    CANDIDATE_METHOD,
    HARMFUL_RE,
    adapter_snapshots,
    decision,
    parse_diagnostics,
    summarize_adapters,
)


def audit(method: str) -> dict:
    candidate = method == CANDIDATE_METHOD
    return {
        "method": method,
        "h15_marker_present": True,
        "diagnostic_count": 1 if candidate else 0,
        "adapter_integrity_pass": True,
        "baseline_adapter_isolated": True,
        "final_episode_present": True,
        "final_metrics_present": True,
        "fixed_route_marker_present": True,
        "signal_only_marker_present": True,
        "harmful_error_count": 0,
    }


class H15DiagnosticParserTests(unittest.TestCase):
    def test_adapter_snapshot_summary(self) -> None:
        lines = []
        for index in range(16):
            payload = {
                "update": 1, "intersection_id": f"I{index}",
                "intersection_rank": index, "adapter_rank": 4,
                "actor_up_norm": 0.1, "critic_up_norm": 0.2,
                "actor_logit_shift_abs_mean": 0.01,
                "critic_value_shift_abs_mean": 0.02,
                "routing_consistency_error": 0, "finite": True,
                "shared_actor_trunk": True, "shared_critic_trunk": True,
                "local_adapter": True, "read_only_observation": True,
                "behavior_input": False,
            }
            lines.append("[LocalAdapterH15] " + json.dumps(payload))
        summary = summarize_adapters(adapter_snapshots("\n".join(lines)))
        self.assertEqual(summary["unique_intersections"], 16)
        self.assertTrue(summary["actor_up_nonzero_all"])
        self.assertTrue(summary["routing_consistent_all"])

    def test_diagnostic_parser_and_safe_harmful_regex(self) -> None:
        text = (
            "[SharedLocalAdapterPPOH15Diagnostic] update=1 adapter_rank=4 "
            "actor_up_norm_min=0.1 actor_up_norm_mean=0.2 "
            "critic_up_norm_min=0.3 critic_up_norm_mean=0.4 "
            "actor_logit_shift_abs_mean=0.01 critic_value_shift_abs_mean=0.02 "
            "routing_consistency_max_abs=0 linked_intersections=16 "
            "distinct_actor_adapters=16 distinct_critic_adapters=16 "
            "finite_intersections=16 behavior_input=False"
        )
        rows = parse_diagnostics(text)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rank"], 4)
        self.assertFalse(rows[0]["behavior"])
        self.assertEqual(HARMFUL_RE.findall(text), [])


class H15FrozenDecisionTests(unittest.TestCase):
    def test_screen_passes_only_frozen_gate(self) -> None:
        paired = []
        for seed, queue in zip((291, 292, 293), (1.0, 0.5, -0.1)):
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
        for seed in (301, 302, 303):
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
