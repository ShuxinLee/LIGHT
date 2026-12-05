import unittest

from scripts.summarize_dbh_h9 import CANDIDATE_METHOD, decision, paired_improvements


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
        "h9_marker_present": True,
        "diagnostic_count": 2 if candidate else 0,
        "provider_integrity_pass": True,
        "conditioning_nonzero": True,
        "fallback_exact": True,
        "baseline_provider_isolated": True,
        "final_episode_present": True,
        "final_metrics_present": True,
        "fixed_route_marker_present": True,
        "signal_only_marker_present": True,
    }


class H9FrozenDecisionTest(unittest.TestCase):
    def test_screen_gate_passes_two_queue_wins_and_guardrails(self):
        baseline = [metric_row("Shared-PPO-LC", seed, 100.0) for seed in (171, 172, 173)]
        candidate = [
            metric_row(CANDIDATE_METHOD, 171, 98.0),
            metric_row(CANDIDATE_METHOD, 172, 99.0),
            metric_row(CANDIDATE_METHOD, 173, 101.0),
        ]
        paired = paired_improvements(baseline + candidate)
        audits = [audit("Shared-PPO-LC") for _ in range(3)] + [audit(CANDIDATE_METHOD) for _ in range(3)]
        result = decision(paired, audits, "screen")
        self.assertEqual(result["queue_seed_wins"], 2)
        self.assertTrue(result["screening_gate_pass"])
        self.assertFalse(result["confirmation_gate_pass"])

    def test_confirmation_requires_frozen_ten_percent_mean_queue_gain(self):
        baseline = [metric_row("Shared-PPO-LC", seed, 100.0) for seed in (181, 182, 183)]
        candidate = [metric_row(CANDIDATE_METHOD, seed, 91.0) for seed in (181, 182, 183)]
        paired = paired_improvements(baseline + candidate)
        audits = [audit("Shared-PPO-LC") for _ in range(3)] + [audit(CANDIDATE_METHOD) for _ in range(3)]
        result = decision(paired, audits, "confirm")
        self.assertFalse(result["confirmation_gate_pass"])
        self.assertFalse(result["aspirational_10pct_queue_target_met"])

    def test_provider_failure_blocks_screen_even_with_queue_wins(self):
        baseline = [metric_row("Shared-PPO-LC", seed, 100.0) for seed in (171, 172, 173)]
        candidate = [metric_row(CANDIDATE_METHOD, seed, 80.0) for seed in (171, 172, 173)]
        paired = paired_improvements(baseline + candidate)
        candidate_audits = [audit(CANDIDATE_METHOD) for _ in range(3)]
        candidate_audits[0]["provider_integrity_pass"] = False
        audits = [audit("Shared-PPO-LC") for _ in range(3)] + candidate_audits
        result = decision(paired, audits, "screen")
        self.assertFalse(result["screening_gate_pass"])


if __name__ == "__main__":
    unittest.main()

