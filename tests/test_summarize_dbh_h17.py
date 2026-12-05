from __future__ import annotations

import json
import unittest

from scripts.summarize_dbh_h17 import (
    BASELINE_METHOD,
    CANDIDATE_METHOD,
    HARMFUL_RE,
    PROVIDER_PREFIX,
    _json_rows,
    aggregate_provider_pass,
    decision,
    provider_pass,
    summarize_provider,
)


def audit(method: str) -> dict:
    candidate = method == CANDIDATE_METHOD
    return {
        "method": method,
        "h17_marker_present": True,
        "diagnostic_count": 1 if candidate else 0,
        "provider_integrity_pass": True,
        "residual_activity_pass": True,
        "baseline_provider_isolated": True,
        "final_episode_present": True,
        "final_metrics_present": True,
        "fixed_route_marker_present": True,
        "signal_only_marker_present": True,
        "no_guidance_marker_present": True,
        "no_reroute_marker_present": True,
        "no_dynamic_assignment_marker_present": True,
        "harmful_error_count": 0,
    }


class H17ProviderDiagnosticTests(unittest.TestCase):
    def test_provider_summary_meets_frozen_probe(self) -> None:
        lines = []
        for index in range(16):
            payload = {
                "intersection_id": f"I{index}",
                "query_count": 240,
                "observed_query_count": 200,
                "nonconstant_action_query_count": 180,
                "temporal_variation": True,
                "type_counts": {
                    "calm": 100 + index,
                    "neutral": 80,
                    "aggressive": 50 + 2 * index,
                },
                "reconciliation_failures": 0,
                "unknown_type_counts": {},
                "read_only": True,
                "current_step_only": True,
            }
            lines.append(PROVIDER_PREFIX + json.dumps(payload))
        summary = summarize_provider(_json_rows("\n".join(lines), PROVIDER_PREFIX))
        self.assertTrue(provider_pass(summary))
        self.assertEqual(summary["unique_intersections"], 16)
        self.assertTrue(summary["spatial_variation"])

    def test_safe_harmful_regex_ignores_normal_action_text(self) -> None:
        text = "action=signal_phase action_space=Discrete(4) phase index mapping valid"
        self.assertEqual(HARMFUL_RE.findall(text), [])

    def test_aggregate_probe_diagnostics_meet_frozen_thresholds(self) -> None:
        self.assertTrue(
            aggregate_provider_pass(
                [
                    {
                        "provider_count": 16,
                        "observed_intersections": 16,
                        "nonconstant_action_intersections": 16,
                        "temporal_variation_intersections": 16,
                        "spatial_variation": True,
                        "all_three_labels_observed": True,
                        "reconciliation_failures": 0,
                        "unknown_type_count": 0,
                        "read_only_all": True,
                        "current_step_only_all": True,
                        "query_count_min": 16,
                        "query_count_max": 16,
                        "topology_valid": True,
                    }
                ]
            )
        )


class H17FrozenDecisionTests(unittest.TestCase):
    def test_screen_passes_only_two_of_three_and_guardrails(self) -> None:
        paired = []
        for seed, queue in zip((331, 332, 333), (1.0, 0.5, -0.1)):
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

    def test_confirmation_requires_ten_percent_mean_queue(self) -> None:
        paired = [
            {
                "seed": seed,
                "queue_win": True,
                "queue_improvement_percent": 9.9,
                "travel_time_improvement_percent": 0.0,
                "delay_improvement_percent": 0.0,
                "throughput_improvement_percent": 0.0,
            }
            for seed in (341, 342, 343)
        ]
        audits = [audit(BASELINE_METHOD) for _ in range(3)] + [
            audit(CANDIDATE_METHOD) for _ in range(3)
        ]
        self.assertFalse(decision(paired, audits, "confirm")["decision_pass"])


if __name__ == "__main__":
    unittest.main()
