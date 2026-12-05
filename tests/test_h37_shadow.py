"""Shadow runtime boundary and independent replay fixtures, no live traffic."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch
from scripts.audit_h37_shadow import independent_window
from scripts.run_h37_shadow import current_tick
from utils.traffic.individual_response_exclusion import observed_crossings, shadow_rows


class ShadowTests(unittest.TestCase):
    def fixture(self):
        layout = [{"tls": "n", "incoming_edge": "e", "index": 0, "via": ":n_0", "receiver": "r_0"}]
        raw = {"time": 10., "lanes": {"e_0": {"length": 400., "speed_limit": 13.89}},
            "vehicles": {"v": {"edge": "e", "lane": "e_0", "position": 260., "speed": 0.,
                "first_tls": ["n", 0, 140., "G"], "response": {"accel": 1.8, "max_speed": 25.}}},
            "phases": {"n": {"green": 0, "yellow_target": None, "phase_age": 10., "state": "G"}}}
        meta = {"layout": layout, "node_order": ["n"], "greens": {"n": ["G", "r", "r", "r"]}}
        return raw, meta

    def test_independent_window_rebuild(self):
        raw, meta = self.fixture()
        for speed in (0., 1., 13.89, 25.):
            for accel in (1.8, 2.4, 3.):
                raw["vehicles"]["v"].update(speed=speed, response={"accel": accel, "max_speed": 25.})
                expected = independent_window(raw, meta, [0], 37100, 0)
                actual = shadow_rows(raw, meta["layout"], meta["node_order"], meta["greens"], [0], 37100, 0)
                self.assertEqual(actual["certificates"], expected["certificates"])
                for a, b in zip(actual["samples"][0]["bounds"], expected["samples"][0]["bounds"]):
                    self.assertAlmostEqual(a, b)

    def test_future_car_not_in_features(self):
        raw, meta = self.fixture()
        raw["vehicles"]["outside"] = dict(raw["vehicles"]["v"], edge="outside", response=None)
        r = shadow_rows(raw, meta["layout"], meta["node_order"], meta["greens"], [0], 37100, 0)
        self.assertEqual([s["vehicle"] for s in r["samples"]], ["v"])

    def test_actual_turn_not_intent_chooses_protected_edges(self):
        raw, meta = self.fixture()
        raw["vehicles"]["v"]["first_tls"] = None
        r = shadow_rows(raw, meta["layout"], meta["node_order"], meta["greens"], [0], 37100, 0)
        self.assertEqual(r["samples"][0]["protected_phases"], [0])

    def test_actual_via_crossing(self):
        raw, meta = self.fixture()
        now = dict(raw, vehicles={"v": dict(raw["vehicles"]["v"], lane=":n_0", edge=":n")})
        self.assertEqual(observed_crossings(raw, now, meta["layout"])[0]["vehicle"], "v")

    def test_disappearance_not_crossing(self):
        raw, meta = self.fixture()
        self.assertEqual(observed_crossings(raw, dict(raw, vehicles={}), meta["layout"]), [])

    def test_direct_receiver_needs_preceding_intent(self):
        raw, meta = self.fixture()
        now = dict(raw, vehicles={"v": dict(raw["vehicles"]["v"], lane="r_0", edge="r")})
        self.assertTrue(observed_crossings(raw, now, meta["layout"])[0]["direct_receiver"])
        raw["vehicles"]["v"]["first_tls"] = None
        self.assertEqual(observed_crossings(raw, now, meta["layout"]), [])

    def test_current_getters_not_oracle(self):
        class Vehicle:
            calls = []
            def getAccel(self, v):
                self.calls.append(("a", v)); return 1.8
            def getMaxSpeed(self, v):
                self.calls.append(("max", v)); return 25.
            def getSpeedFactor(self, v):
                self.calls.append(("factor", v)); return .943
            def getAllowedSpeed(self, v):
                self.calls.append(("allowed", v)); return 13.
        from types import SimpleNamespace
        vehicle = Vehicle()
        world = SimpleNamespace(eng=SimpleNamespace(vehicle=vehicle), intersections=[])
        with patch("utils.traffic.h33_causal_telemetry.collect_tick", return_value={"vehicles": {"v": {}}}):
            r = current_tick(world, [], {"style_types": {}})
        self.assertEqual(r["vehicles"]["v"]["response"], {"accel": 1.8, "max_speed": 25.})
        self.assertEqual(len(vehicle.calls), 4)

    def test_all_new_files_no_forbidden_api(self):
        root = Path(__file__).resolve().parents[1]
        banned = {"getFollowSpeed", "getStopSpeed", "getLoadedIDList", "setSpeed", "setAcceleration", "setRoute",
                  "setRouteID", "rerouteTraveltime", "rerouteEffort", "changeLane", "changeTarget", "saveState", "loadState"}
        for name in ("scripts/run_h37_shadow.py", "scripts/audit_h37_shadow.py", "utils/traffic/individual_response_exclusion.py"):
            tree = ast.parse((root / name).read_text())
            self.assertFalse(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in banned for n in ast.walk(tree)))


if __name__ == "__main__":
    unittest.main()
