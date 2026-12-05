"""Current-data fixtures, not traffic/control evidence."""

from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np

from utils.traffic.h31_current_features import encode_node


def fixture() -> dict:
    return {"phases": [{"links": [["in", "out"]]} for _ in range(4)],
            "current_green": 2, "in_yellow": False, "phase_age": 15.,
            "lanes": {"in": {"length": 75., "speeds": [0., 5.]},
                      "out": {"length": 150., "speeds": [0., 8., 9.]}},
            "vehicles": [
                {"assignment": [{"pair": ["in", "out"], "weight": 1.}],
                 "speed": 0., "speed_ratio": 0., "distance_ratio": .1, "style": 0},
                {"assignment": [{"pair": ["in", "out"], "weight": 1.}],
                 "speed": 5., "speed_ratio": .5, "distance_ratio": .5, "style": 2}]}


class CurrentFeaturesTests(unittest.TestCase):
    def test_shapes(self) -> None:
        x, b, mask = encode_node(fixture())
        self.assertEqual(x.shape, (4, 10)); self.assertEqual(b.shape, (4, 3))
        self.assertEqual(mask.shape, (4,))

    def test_exact_features(self) -> None:
        x, _, _ = encode_node(fixture())
        np.testing.assert_allclose(x[0], [.1, .2, .25, .15, .05, .5, .3, -.1, 0, .25])

    def test_centered_style(self) -> None:
        _, b, mask = encode_node(fixture())
        self.assertTrue(mask.all())
        np.testing.assert_allclose(b[0], [1 / 6, -1 / 3, 1 / 6])

    def test_missing_one_label_zero_not_renormalized(self) -> None:
        raw = fixture(); raw["vehicles"][1]["style"] = None
        _, b, mask = encode_node(raw)
        self.assertFalse(mask.any()); self.assertTrue(np.all(b == 0))

    def test_no_vehicles(self) -> None:
        raw = fixture(); raw["vehicles"] = []
        x, b, mask = encode_node(raw)
        self.assertTrue(np.isfinite(x).all()); self.assertTrue(np.all(b == 0))
        self.assertFalse(mask.any())

    def test_receiver_deduplicated(self) -> None:
        raw = fixture(); raw["phases"][0]["links"].append(["in", "out"])
        a, _, _ = encode_node(raw)
        self.assertAlmostEqual(float(a[0, 3]), .15)

    def test_native_current_green_and_yellow(self) -> None:
        raw = fixture(); x, _, _ = encode_node(raw)
        np.testing.assert_array_equal(x[:, 8], [0, 0, 1, 0])
        raw["in_yellow"] = True; x, _, _ = encode_node(raw)
        self.assertTrue(np.all(x[:, 8] == 0))

    def test_phase_age_cap(self) -> None:
        raw = fixture(); raw["phase_age"] = 120.
        self.assertTrue(np.all(encode_node(raw)[0][:, 9] == 1))

    def test_speed_ratio_not_clamped(self) -> None:
        raw = fixture(); raw["vehicles"][0]["speed_ratio"] = 1.08
        self.assertAlmostEqual(float(encode_node(raw)[0][0, 2]), .79, places=6)

    def test_signed_pressure_kept(self) -> None:
        self.assertLess(float(encode_node(fixture())[0][0, 7]), 0)

    def test_fractional_assignment(self) -> None:
        raw = fixture()
        for v in raw["vehicles"]:
            v["assignment"][0]["weight"] = .5
        self.assertAlmostEqual(float(encode_node(raw)[0][0, 1]), .1)

    def test_exact_native_order(self) -> None:
        raw = fixture(); raw["phases"][3]["links"] = [["out", "in"]]
        x, _, _ = encode_node(raw)
        self.assertNotEqual(float(x[0, 1]), float(x[3, 1]))

    def test_no_future_field_dependency(self) -> None:
        raw = fixture(); a = encode_node(raw)
        raw["future_departures"] = [999]; raw["future_turn"] = "not_read"
        for x, y in zip(a, encode_node(raw)):
            np.testing.assert_array_equal(x, y)

    def test_wrong_phase_count(self) -> None:
        raw = fixture(); raw["phases"].pop()
        with self.assertRaises(ValueError): encode_node(raw)

    def test_bad_scale(self) -> None:
        with self.assertRaises(ValueError): encode_node(fixture(), 0)

    def test_bad_lane_length(self) -> None:
        raw = fixture(); raw["lanes"]["in"]["length"] = 0
        with self.assertRaises(ValueError): encode_node(raw)

    def test_nonfinite_not_defaulted(self) -> None:
        raw = fixture(); raw["vehicles"][0]["speed_ratio"] = np.nan
        with self.assertRaises(ValueError): encode_node(raw)

    def test_input_not_mutated(self) -> None:
        raw = fixture(); old = deepcopy(raw); encode_node(raw)
        self.assertEqual(old, raw)

    def test_independent_feature_reconstruction(self) -> None:
        from scripts.audit_h31_current_feature_probe import rebuild_features
        raw = fixture()
        for a, b in zip(encode_node(raw), rebuild_features(raw, 7.5)):
            np.testing.assert_allclose(a, b, atol=1e-6)

    def test_signed_delay_preserved_by_independent_rebuild(self) -> None:
        from scripts.audit_h31_current_feature_probe import rebuild_tick
        raw = {"nodes": {"i": {"roads": [["a"]]}},
               "lanes": {"a": {"speeds": [10.8], "limit": 10.}}, "reward_raw": []}
        q, d, _ = rebuild_tick(raw)
        self.assertEqual(q, 0); self.assertAlmostEqual(d, -.08)

    def test_queue_node_sum_not_lane_average(self) -> None:
        from scripts.audit_h31_current_feature_probe import rebuild_tick
        raw = {"nodes": {"i": {"roads": [["a", "b"]]}},
               "lanes": {"a": {"speeds": [0., 0.], "limit": 10.},
                         "b": {"speeds": [0.], "limit": 10.}}, "reward_raw": []}
        self.assertEqual(rebuild_tick(raw)[0], 3)

    def test_native_detector_reward_separate_from_stopped_queue(self) -> None:
        from scripts.audit_h31_current_feature_probe import rebuild_tick
        raw = {"nodes": {"i": {"roads": [["a"]]}},
               "lanes": {"a": {"speeds": [5.], "limit": 10.}},
               "reward_raw": [{"incoming_detector_queue": [[8.]], "incoming_counts": [2.], "outgoing_counts": [0.]}]}
        q, _, r = rebuild_tick(raw)
        self.assertEqual(q, 0); self.assertEqual(r, [-9.])


if __name__ == "__main__": unittest.main()
