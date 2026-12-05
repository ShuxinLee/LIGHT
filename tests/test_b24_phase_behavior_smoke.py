from __future__ import annotations

import json
import unittest

from scripts.run_b24_phase_behavior_smoke import MARKER, METHODS, parse_mechanism


class B24SmokeTests(unittest.TestCase):
    def test_matrix_is_paired_and_minimal(self) -> None:
        self.assertEqual(set(METHODS), {"ppo", "pbr_ppo"})
        self.assertEqual(METHODS["ppo"][1], "ppo")
        self.assertEqual(METHODS["pbr_ppo"][1], "phase_behavior_residual_ppo")

    def test_parse_mechanism_aggregates_ranks(self) -> None:
        rows = []
        for rank in range(16):
            record = {
                "rank": rank,
                "type_counts": {"calm": 1, "neutral": 1, "aggressive": 1},
                "nonconstant_action_query_count": 1,
                "reconciliation_failures": 0,
                "unknown_type_counts": {},
                "phase_out_weight_norm": 0.1,
            }
            rows.append(MARKER + json.dumps(record))
        result = parse_mechanism("\n".join(rows))
        self.assertEqual(result["ranks"], list(range(16)))
        self.assertEqual(result["nonconstant_action_ranks"], 16)
        self.assertEqual(result["residual_nonzero_ranks"], 16)
        self.assertTrue(result["all_three_labels_observed"])


if __name__ == "__main__":
    unittest.main()
