"""Causal predictor fixtures; no simulation or future traffic input."""
from __future__ import annotations

from copy import deepcopy
import unittest

from utils.traffic.individual_arrival_release import (
    FixedWindowLabels, PHYSICAL_FEATURES, current_rows, model_input, permuted_styles,
)


def fixture() -> tuple[dict, list, list, dict, dict]:
    nodes = [f"J{i}" for i in range(16)]
    layout = [{"tls": n, "index": 0, "incoming_edge": f"e{i}", "incoming": f"e{i}_0",
        "receiver": f"o{i}_0", "via": f":{n}"} for i, n in enumerate(nodes)]
    phases = {n: {"green": 0, "yellow_target": None, "phase_age": 20., "state": "G"} for n in nodes}
    lanes = {f"e{i}_0": {"length": 100., "speed_limit": 10., "occupancy_percent": 0., "ids": []} for i in range(16)}
    lanes.update({f"o{i}_0": {"length": 100., "speed_limit": 10., "occupancy_percent": 0., "ids": []} for i in range(16)})
    car = {"edge": "e0", "lane": "e0_0", "position": 70., "speed": 0., "acceleration": 0.,
           "leader": None, "style": 0, "first_tls": ["J0", 0, 30., "G"]}
    lanes["e0_0"]["ids"] = ["a"]
    raw = {"time": 0., "vehicles": {"a": car}, "lanes": lanes, "phases": phases}
    greens = {node: ["G", "r", "g", "s"] for node in nodes}
    cfg = {"stopped_threshold": .1, "start_threshold": .5, "feature_radius_m": 200,
        "arrival_radius_m": 20, "step_seconds": .5, "action_ticks": 20,
        "window_seconds": 10, "yellow_seconds": 3}
    return raw, layout, nodes, greens, cfg


class PredictorFixtures(unittest.TestCase):
    def setUp(self) -> None:
        self.raw, self.layout, self.nodes, self.greens, self.cfg = fixture()
        self.rows = current_rows(self.raw, self.layout, self.nodes, self.greens, [0] * 16, self.cfg, 35199, 0)

    def test_exact_physical_input_order(self) -> None:
        self.assertEqual(len(PHYSICAL_FEATURES), 23)
        self.assertEqual(self.rows[0]["physical"], [30.,0.,0.,10.,200.,10.,0.,0.,0.,0.,1.,20.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.])

    def test_dimensions_and_style_only_difference(self) -> None:
        row = dict(self.rows[0], permuted_style=2)
        self.assertEqual(len(model_input(row, "physical")), 26)
        self.assertEqual(model_input(row, "behavior")[:23], model_input(row, "physical")[:23])
        self.assertEqual(model_input(row, "physical")[-3:], [0.,0.,0.])
        self.assertEqual(model_input(row, "behavior")[-3:], [1.,0.,0.])
        self.assertEqual(model_input(row, "permutation")[-3:], [0.,0.,1.])

    def test_missing_label_zero_block(self) -> None:
        row = dict(self.rows[0], style=None, permuted_style=None)
        self.assertEqual(model_input(row, "physical"), model_input(row, "behavior"))

    def test_current_geometry_only_eligibility(self) -> None:
        self.assertEqual(self.rows[0]["eligible"], [True,True,True])
        self.raw["vehicles"]["a"].update(position=90., speed=5.)
        row = current_rows(self.raw, self.layout, self.nodes, self.greens, [0] * 16, self.cfg, 35199, 0)[0]
        self.assertEqual(row["eligible"], [False,True,False])

    def test_radius_not_future_success_selection(self) -> None:
        self.raw["lanes"]["e0_0"]["length"] = 300.
        self.assertEqual(current_rows(self.raw, self.layout, self.nodes, self.greens, [0] * 16, self.cfg, 35199, 0), [])

    def test_unknown_intent_is_explicit_failure(self) -> None:
        self.raw["vehicles"]["a"]["first_tls"] = None
        with self.assertRaisesRegex(ValueError, "unknown current"):
            current_rows(self.raw, self.layout, self.nodes, self.greens, [0] * 16, self.cfg, 35199, 0)

    def test_original_four_actions(self) -> None:
        with self.assertRaises(ValueError):
            current_rows(self.raw, self.layout, self.nodes, self.greens, [4] * 16, self.cfg, 35199, 0)

    def test_known_committed_switch_delay(self) -> None:
        row = current_rows(self.raw, self.layout, self.nodes, self.greens, [1] * 16, self.cfg, 35199, 0)[0]
        self.assertEqual(row["physical"][12], 3.)
        self.assertEqual(row["physical"][-1], 1.)
        self.assertEqual(row["physical"][18:22], [1.,0.,0.,0.])

    def test_partial_window_cannot_be_completed(self) -> None:
        labels = FixedWindowLabels(self.rows, self.raw, self.layout, self.cfg)
        with self.assertRaisesRegex(ValueError, "partial"):
            labels.finish()

    def test_noncrossers_retained_with_censoring(self) -> None:
        labels = FixedWindowLabels(self.rows, self.raw, self.layout, self.cfg)
        for tick in range(1, 21):
            row = deepcopy(self.raw)
            row["time"] = tick * .5
            labels.tick(row)
        out = labels.finish()[0]
        self.assertEqual(out["event"], [0,0,0])
        self.assertEqual(out["restricted_time"], [10.,10.,10.])
        self.assertEqual(out["censored"], [True,True,True])

    def test_distinct_arrival_start_and_release(self) -> None:
        labels = FixedWindowLabels(self.rows, self.raw, self.layout, self.cfg)
        for tick in range(1, 21):
            row = deepcopy(self.raw)
            row["time"] = tick * .5
            if tick >= 2:
                row["vehicles"]["a"]["speed"] = .5
            if tick >= 4:
                row["vehicles"]["a"]["position"] = 80.
            if tick >= 6:
                row["vehicles"]["a"].update(lane=":J0", edge=":J0", first_tls=None)
            labels.tick(row)
        out = labels.finish()[0]
        self.assertEqual(out["event"], [1,1,1])
        self.assertEqual(out["restricted_time"], [2.,3.,1.])

    def test_clock_discontinuity_fails(self) -> None:
        labels = FixedWindowLabels(self.rows, self.raw, self.layout, self.cfg)
        row = deepcopy(self.raw)
        row["time"] = 1.
        with self.assertRaises(ValueError):
            labels.tick(row)

    def test_permutation_multiset_missing_positions_and_current_group(self) -> None:
        rows = [dict(self.rows[0], vehicle=str(i), style=s) for i,s in enumerate([0,1,None,2,0,1])]
        values = permuted_styles(rows, 35104)
        self.assertIsNone(values[2])
        self.assertEqual(sorted(s for s in values if s is not None), [0,0,1,1,2])
        self.assertEqual(values, permuted_styles(rows, 35104))

    def test_no_id_time_seed_or_future_as_feature(self) -> None:
        self.assertFalse(set(PHYSICAL_FEATURES) & {"vehicle", "seed", "node", "time", "future_route", "type"})


if __name__ == "__main__":
    unittest.main()
