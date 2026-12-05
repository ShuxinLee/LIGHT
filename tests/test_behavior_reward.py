import math
import unittest

import numpy as np

from utils.behavior.reward import (
    apply_behavior_reward,
    apply_behavior_reward_for_intersection,
    behavior_reward_components,
    compute_behavior_risk_weight,
)


ENABLED_CONFIG = {
    "behavior_data": {"enabled": True},
    "behavior_reward": {
        "enabled": True,
        "mode": "risk_weighted_queue",
        "lambda_aggressive": 0.2,
        "lambda_entropy": 0.1,
        "normalize_entropy": True,
        "clip_risk_weight": True,
        "min_risk_weight": 1.0,
        "max_risk_weight": 1.5,
        "log_components": True,
    },
}

BEHAVIOR_LOW_RISK = {
    "calm_share": 0.7,
    "neutral_share": 0.2,
    "aggressive_share": 0.1,
    "behavior_entropy": 0.2,
    "dominant_style": "calm",
    "total_trip_count": 10,
}

BEHAVIOR_HIGH_RISK = {
    "calm_share": 0.1,
    "neutral_share": 0.2,
    "aggressive_share": 0.7,
    "behavior_entropy": math.log(3.0),
    "dominant_style": "aggressive",
    "total_trip_count": 10,
}


class FakeBehaviorProvider:
    def get_behavior(self, intersection_id, sim_time):
        if intersection_id == "missing":
            raise KeyError(intersection_id)
        return BEHAVIOR_HIGH_RISK


class BehaviorRewardTest(unittest.TestCase):
    def test_behavior_reward_disabled_returns_base_reward(self):
        config = {
            "behavior_data": {"enabled": True},
            "behavior_reward": {"enabled": False},
        }

        self.assertEqual(apply_behavior_reward(-10.0, BEHAVIOR_HIGH_RISK, config), -10.0)

    def test_behavior_data_disabled_returns_base_reward(self):
        config = {
            "behavior_data": {"enabled": False},
            "behavior_reward": {"enabled": True},
        }

        self.assertEqual(apply_behavior_reward(-10.0, BEHAVIOR_HIGH_RISK, config), -10.0)

    def test_missing_provider_returns_base_reward_without_crashing(self):
        result = apply_behavior_reward_for_intersection(
            base_reward=-10.0,
            intersection_id="J1",
            sim_time=0,
            behavior_provider=None,
            config=ENABLED_CONFIG,
        )

        self.assertEqual(result, -10.0)

    def test_negative_reward_penalty_is_amplified(self):
        result = apply_behavior_reward(-10.0, BEHAVIOR_HIGH_RISK, ENABLED_CONFIG)

        self.assertLess(result, -10.0)

    def test_aggressive_share_increases_risk_weight(self):
        low = dict(BEHAVIOR_LOW_RISK, behavior_entropy=0.5)
        high = dict(low, aggressive_share=0.8)

        self.assertGreater(
            compute_behavior_risk_weight(high, ENABLED_CONFIG),
            compute_behavior_risk_weight(low, ENABLED_CONFIG),
        )

    def test_entropy_increases_risk_weight(self):
        low = dict(BEHAVIOR_LOW_RISK, aggressive_share=0.3, behavior_entropy=0.1)
        high = dict(low, behavior_entropy=math.log(3.0))

        self.assertGreater(
            compute_behavior_risk_weight(high, ENABLED_CONFIG),
            compute_behavior_risk_weight(low, ENABLED_CONFIG),
        )

    def test_risk_weight_is_clipped_to_max(self):
        config = {
            "behavior_data": {"enabled": True},
            "behavior_reward": {
                **ENABLED_CONFIG["behavior_reward"],
                "lambda_aggressive": 10.0,
                "lambda_entropy": 10.0,
                "max_risk_weight": 1.2,
            },
        }

        self.assertAlmostEqual(
            compute_behavior_risk_weight(BEHAVIOR_HIGH_RISK, config),
            1.2,
        )

    def test_missing_intersection_uses_uniform_default_behavior(self):
        result = apply_behavior_reward_for_intersection(
            base_reward=-9.0,
            intersection_id="missing",
            sim_time=0,
            behavior_provider=FakeBehaviorProvider(),
            config=ENABLED_CONFIG,
        )
        expected_weight = 1.0 + 0.2 * (1.0 / 3.0) + 0.1 * 1.0

        self.assertAlmostEqual(result, -9.0 * expected_weight)

    def test_list_reward_is_processed_without_in_place_mutation(self):
        reward = [-10.0, 5.0]
        snapshot = list(reward)

        result = apply_behavior_reward(reward, BEHAVIOR_HIGH_RISK, ENABLED_CONFIG)

        self.assertEqual(reward, snapshot)
        self.assertIsInstance(result, list)
        self.assertLess(result[0], reward[0])
        self.assertEqual(result[1], reward[1])

    def test_numpy_reward_is_processed_without_in_place_mutation(self):
        reward = np.array([-10.0, 5.0], dtype=np.float32)
        snapshot = reward.copy()

        result = apply_behavior_reward(reward, BEHAVIOR_HIGH_RISK, ENABLED_CONFIG)

        np.testing.assert_array_equal(reward, snapshot)
        self.assertIsInstance(result, np.ndarray)
        self.assertLess(result[0], reward[0])
        self.assertEqual(result[1], reward[1])

    def test_dict_reward_is_processed_without_in_place_mutation(self):
        reward = {"J1": -10.0, "J2": 5.0}
        snapshot = dict(reward)

        result = apply_behavior_reward(reward, BEHAVIOR_HIGH_RISK, ENABLED_CONFIG)

        self.assertEqual(reward, snapshot)
        self.assertIsInstance(result, dict)
        self.assertLess(result["J1"], reward["J1"])
        self.assertEqual(result["J2"], reward["J2"])

    def test_log_components_include_reward_and_behavior_terms(self):
        adjusted = apply_behavior_reward(-10.0, BEHAVIOR_HIGH_RISK, ENABLED_CONFIG)
        components = behavior_reward_components(
            -10.0, adjusted, BEHAVIOR_HIGH_RISK, ENABLED_CONFIG
        )

        self.assertEqual(components["base_reward"], -10.0)
        self.assertEqual(components["behavior_adjusted_reward"], adjusted)
        self.assertIn("risk_weight", components)
        self.assertEqual(components["aggressive_share"], BEHAVIOR_HIGH_RISK["aggressive_share"])
        self.assertAlmostEqual(components["entropy_norm"], 1.0)


if __name__ == "__main__":
    unittest.main()
