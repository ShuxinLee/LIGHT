import math
import unittest

import pandas as pd

from utils.behavior.behavior_perturbation import get_behavior_with_perturbation


class _Mapping:
    mapping = {"J1": (1, 1), "J2": (2, 2), "J3": (3, 3)}

    def get_grid(self, intersection_id):
        return self.mapping.get(intersection_id)


class _Provider:
    def __init__(self):
        self.mapping = _Mapping()
        self.time_bin_minutes = 15
        self.start = pd.Timestamp("2024-01-01 07:00:00")
        self._index = {}
        for grid, calm in [((1, 1), 0.1), ((2, 2), 0.5), ((3, 3), 0.8)]:
            for offset in (0, 15, 30):
                ts = self.start + pd.Timedelta(minutes=offset)
                neutral = 0.6 - calm / 2.0
                aggressive = 1.0 - calm - neutral
                self._index[(grid[0], grid[1], ts)] = {
                    "calm_share": calm,
                    "neutral_share": neutral,
                    "aggressive_share": aggressive,
                    "behavior_entropy": math.log(2.5),
                    "dominant_style": "neutral",
                    "total_trip_count": 10 + offset,
                    "trip_count": 10 + offset,
                    "time_bin": str(ts),
                    "mapped_grid_id": f"{grid[0]},{grid[1]}",
                }

    def _align_time_bin(self, sim_time):
        ts = pd.Timestamp(sim_time)
        minute = (ts.minute // self.time_bin_minutes) * self.time_bin_minutes
        return ts.replace(minute=minute, second=0, microsecond=0)

    def get_behavior(self, intersection_id, sim_time):
        grid = self.mapping.get_grid(intersection_id)
        ts = self._align_time_bin(sim_time)
        result = dict(self._index[(grid[0], grid[1], ts)])
        return result


def _config(mode, **extra):
    cfg = {"behavior_perturbation": {"enabled": True, "mode": mode, "seed": 7, "shift_bins": 1}}
    cfg["behavior_perturbation"].update(extra)
    return cfg


class BehaviorPerturbationTest(unittest.TestCase):
    def test_none_keeps_original_behavior(self):
        provider = _Provider()
        original = provider.get_behavior("J1", "2024-01-01 07:00:00")
        result = get_behavior_with_perturbation(
            provider, "J1", "2024-01-01 07:00:00", {"behavior_perturbation": {"enabled": False}}
        )
        self.assertEqual(result["calm_share"], original["calm_share"])
        self.assertFalse(result["is_perturbed"])

    def test_time_shift_changes_used_time_bin(self):
        provider = _Provider()
        result = get_behavior_with_perturbation(
            provider, "J1", "2024-01-01 07:00:00", _config("time_shift_behavior", shift_bins=1)
        )
        self.assertTrue(result["is_perturbed"])
        self.assertIn("07:15:00", result["used_time_bin"])

    def test_space_shuffle_changes_intersection(self):
        provider = _Provider()
        result = get_behavior_with_perturbation(
            provider, "J1", "2024-01-01 07:00:00", _config("space_shuffle_behavior")
        )
        self.assertTrue(result["is_perturbed"])
        self.assertNotEqual(result["used_intersection"], "J1")

    def test_random_behavior_is_seed_reproducible_and_uses_real_rows(self):
        provider = _Provider()
        a = get_behavior_with_perturbation(
            provider, "J1", "2024-01-01 07:00:00", _config("random_behavior")
        )
        b = get_behavior_with_perturbation(
            provider, "J1", "2024-01-01 07:00:00", _config("random_behavior")
        )
        real_calm_values = {row["calm_share"] for row in provider._index.values()}
        self.assertEqual(a["used_time_bin"], b["used_time_bin"])
        self.assertIn(a["calm_share"], real_calm_values)
        self.assertTrue(a["is_perturbed"])

    def test_confidence_zero_sets_uniform_entropy(self):
        provider = _Provider()
        result = get_behavior_with_perturbation(
            provider, "J1", "2024-01-01 07:00:00", _config("confidence_zero")
        )
        self.assertTrue(result["is_perturbed"])
        self.assertAlmostEqual(result["behavior_entropy"], math.log(3.0))
        self.assertEqual(result["confidence_override"], 0.0)


if __name__ == "__main__":
    unittest.main()
