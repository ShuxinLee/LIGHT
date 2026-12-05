from __future__ import annotations

import unittest

import numpy as np

from utils.behavior.required_green_time_prior import (
    SERVICE_SECONDS,
    fused_action,
    required_green_seconds,
    stable_rank_scores,
)


class H23RequiredGreenTimePriorTest(unittest.TestCase):
    def test_registered_service_constants(self) -> None:
        self.assertEqual(SERVICE_SECONDS["behavior_calm"], {"startup": 1.0, "headway": 3.0})
        self.assertEqual(SERVICE_SECONDS["behavior_neutral"], {"startup": 0.9, "headway": 2.6})
        self.assertEqual(SERVICE_SECONDS["behavior_aggressive"], {"startup": 0.8, "headway": 2.4})

    def test_lane_demand_uses_leader_startup_and_follower_headways(self) -> None:
        self.assertAlmostEqual(required_green_seconds([]), 0.0)
        self.assertAlmostEqual(required_green_seconds(["behavior_calm"]), 1.0)
        self.assertAlmostEqual(
            required_green_seconds(
                ["behavior_calm", "behavior_neutral", "behavior_aggressive"]
            ),
            6.0,
        )

    def test_unknown_type_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            required_green_seconds(["passenger"])

    def test_stable_borda_rank(self) -> None:
        np.testing.assert_array_equal(stable_rank_scores([2.0, 4.0, 4.0, 1.0]), [1, 3, 2, 0])

    def test_equal_rank_fusion_has_no_coefficient(self) -> None:
        baseline, candidate, combined = fused_action(
            [4.0, 3.0, 2.0, 1.0], [0.0, 1.0, 4.0, 3.0]
        )
        self.assertEqual(baseline, 0)
        self.assertEqual(candidate, 2)
        self.assertEqual(combined, [3.0, 3.0, 4.0, 2.0])

    def test_fusion_tie_prefers_ppo_logit_then_lowest_index(self) -> None:
        baseline, candidate, _ = fused_action([4.0, 3.0], [1.0, 2.0])
        self.assertEqual(baseline, 0)
        self.assertEqual(candidate, 0)


if __name__ == "__main__":
    unittest.main()
