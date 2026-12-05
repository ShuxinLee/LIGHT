import math
import unittest

import numpy as np

from utils.behavior.observation import (
    append_behavior_features_to_observation,
    behavior_state_feature_dim,
)
from utils.logger import build_config
from argparse import Namespace


ENABLED_CONFIG = {
    "behavior_data": {"enabled": True},
    "behavior_state": {
        "enabled": True,
        "features": [
            "calm_share",
            "neutral_share",
            "aggressive_share",
            "behavior_entropy",
        ],
        "normalize_entropy": True,
    },
}


class FakeBehaviorProvider:
    def get_behavior(self, intersection_id, sim_time):
        if intersection_id == "missing":
            raise KeyError(intersection_id)
        return {
            "calm_share": 0.2,
            "neutral_share": 0.5,
            "aggressive_share": 0.3,
            "behavior_entropy": math.log(2.0),
            "dominant_style": "neutral",
            "total_trip_count": 10,
        }


class BehaviorStateObservationTest(unittest.TestCase):
    def test_behavior_state_disabled_keeps_list_observation_unchanged(self):
        config = {
            "behavior_data": {"enabled": True},
            "behavior_state": {"enabled": False},
        }
        original = [1.0, 2.0, 3.0]

        result = append_behavior_features_to_observation(
            original, "J1", 0, FakeBehaviorProvider(), config
        )

        self.assertEqual(result, original)
        self.assertIsNot(result, original)

    def test_behavior_data_disabled_keeps_numpy_observation_unchanged(self):
        config = {
            "behavior_data": {"enabled": False},
            "behavior_state": {"enabled": True},
        }
        original = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        result = append_behavior_features_to_observation(
            original, "J1", 0, FakeBehaviorProvider(), config
        )

        np.testing.assert_array_equal(result, original)
        self.assertIsNot(result, original)

    def test_provider_enabled_appends_four_behavior_features(self):
        original = [1.0, 2.0]

        result = append_behavior_features_to_observation(
            original, "J1", 0, FakeBehaviorProvider(), ENABLED_CONFIG
        )

        self.assertEqual(len(result), 6)
        self.assertEqual(result[:2], original)
        self.assertAlmostEqual(result[2], 0.2)
        self.assertAlmostEqual(result[3], 0.5)
        self.assertAlmostEqual(result[4], 0.3)
        self.assertAlmostEqual(result[5], math.log(2.0) / math.log(3.0))

    def test_entropy_is_normalized_to_unit_interval(self):
        result = append_behavior_features_to_observation(
            [0.0], "J1", 0, FakeBehaviorProvider(), ENABLED_CONFIG
        )

        entropy_norm = result[-1]
        self.assertGreaterEqual(entropy_norm, 0.0)
        self.assertLessEqual(entropy_norm, 1.0)
        self.assertAlmostEqual(entropy_norm, math.log(2.0) / math.log(3.0))

    def test_missing_intersection_appends_uniform_default(self):
        result = append_behavior_features_to_observation(
            [9.0], "missing", 0, FakeBehaviorProvider(), ENABLED_CONFIG
        )

        self.assertAlmostEqual(result[1], 1.0 / 3.0)
        self.assertAlmostEqual(result[2], 1.0 / 3.0)
        self.assertAlmostEqual(result[3], 1.0 / 3.0)
        self.assertAlmostEqual(result[4], 1.0)

    def test_original_observation_is_not_modified_in_place(self):
        original = [1.0, 2.0]
        snapshot = list(original)

        _ = append_behavior_features_to_observation(
            original, "J1", 0, FakeBehaviorProvider(), ENABLED_CONFIG
        )

        self.assertEqual(original, snapshot)

    def test_numpy_array_observation_can_be_appended(self):
        original = np.array([1.0, 2.0], dtype=np.float32)

        result = append_behavior_features_to_observation(
            original, "J1", 0, FakeBehaviorProvider(), ENABLED_CONFIG
        )

        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape[0], original.shape[0] + 4)
        np.testing.assert_array_equal(original, np.array([1.0, 2.0], dtype=np.float32))

    def test_list_observation_can_be_appended(self):
        result = append_behavior_features_to_observation(
            [1.0, 2.0], "J1", 0, FakeBehaviorProvider(), ENABLED_CONFIG
        )

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 6)

    def test_observation_dimension_increases_by_feature_count(self):
        n = 12

        self.assertEqual(behavior_state_feature_dim(ENABLED_CONFIG), 4)
        result = append_behavior_features_to_observation(
            np.zeros(n), "J1", 0, FakeBehaviorProvider(), ENABLED_CONFIG
        )

        self.assertEqual(result.shape[0], n + 4)

    def test_base_configs_disable_behavior_state_by_default(self):
        for task, agent in (
            ("tsc", "fixedtime"),
            ("tsc_preemption", "fixedtime"),
            ("tsc_preemption_routeEMV", "fixedtime"),
        ):
            args = Namespace(
                task=task,
                agent=agent,
                world="sumo",
                network="sumo4x4",
                prefix="",
                seed=None,
                debug=True,
                interface="libsumo",
                delay_type="apx",
                thread_num=4,
                ngpu="0",
                dataset="onfly",
            )
            config, _ = build_config(args)

            self.assertFalse(config["world"]["behavior_data"]["enabled"])
            self.assertFalse(config["world"]["behavior_state"]["enabled"])


if __name__ == "__main__":
    unittest.main()
