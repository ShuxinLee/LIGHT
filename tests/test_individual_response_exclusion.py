"""Explicit mathematical fixtures; no traffic data or old heldout reuse."""
import unittest
from utils.traffic.individual_response_exclusion import profile_bound, shadow_rows, upper_distance


class ResponseTests(unittest.TestCase):
    def test_unsaturated_closed_form(self):
        self.assertAlmostEqual(upper_distance(0., 1.8, 25.), 94.5)
        self.assertAlmostEqual(upper_distance(2., 1.8, 25.), 114.5)

    def test_saturation(self):
        self.assertAlmostEqual(upper_distance(25., 3., 25.), 250.)
        self.assertAlmostEqual(upper_distance(0., 3., 25.), 152.)

    def test_current_overspeed_conservative(self):
        self.assertEqual(upper_distance(26., 3., 25.), 260.)

    def test_invalid(self):
        for args in ((-1., 3., 25.), (1., 0., 25.), (1., 3., float("nan"))):
            with self.assertRaises(ValueError):
                upper_distance(*args)
        with self.assertRaises(ValueError):
            upper_distance(1., 3., 25., seconds=.75)

    def test_exact_missing_fallback(self):
        for speed in (0., 5., 15., 25.):
            self.assertEqual(profile_bound({"speed": speed, "response": None}), upper_distance(speed, 3., 25.))

    def test_monotone(self):
        for speed in range(26):
            for a in (1.8, 2.4, 3.):
                self.assertLessEqual(upper_distance(speed, a, 25.), upper_distance(speed, 3., 25.))

    def fixture(self):
        layout = [{"tls": "n", "incoming_edge": "e", "index": 0}]
        raw = {"time": 10., "lanes": {"e_0": {"length": 400., "speed_limit": 13.89}},
               "vehicles": {"v": {"edge": "e", "lane": "e_0", "position": 260., "speed": 0.,
                                   "response": {"accel": 1.8, "max_speed": 25.}}},
               "phases": {"n": {"green": 0, "yellow_target": None}}}
        return raw, layout

    def test_discordant_certificate(self):
        raw, layout = self.fixture()
        r = shadow_rows(raw, layout, ["n"], {"n": ["G", "r", "r", "r"]}, [0], 37100, 0)
        self.assertEqual(r["certificates"][0]["no_protected_discharge"], [False, True, True])

    def test_yellow_and_switch_abstain(self):
        raw, layout = self.fixture()
        raw["phases"]["n"]["yellow_target"] = 1
        r = shadow_rows(raw, layout, ["n"], {"n": ["G", "r", "r", "r"]}, [1], 37100, 0)
        self.assertEqual(r["certificates"][0]["no_protected_discharge"], [False]*3)

    def test_boundary_not_excluded(self):
        raw, layout = self.fixture()
        raw["vehicles"]["v"]["position"] = 400. - 94.5
        r = shadow_rows(raw, layout, ["n"], {"n": ["G", "r", "r", "r"]}, [0], 37100, 0)
        self.assertTrue(all(r["samples"][0]["possible"]))

    def test_permutation_missing_and_multiset(self):
        raw, layout = self.fixture()
        original = raw["vehicles"]["v"]
        raw["vehicles"].update(w=dict(original, response={"accel": 3., "max_speed": 25.}),
                               missing=dict(original, response=None))
        r = shadow_rows(raw, layout, ["n"], {"n": ["G", "r", "r", "r"]}, [0], 37100, 3)
        rows = r["samples"]
        self.assertEqual(sorted(x["response"]["accel"] for x in rows if x["response"]),
                         sorted(x["permuted_response"]["accel"] for x in rows if x["permuted_response"]))
        self.assertIsNone(next(x for x in rows if x["vehicle"] == "missing")["permuted_response"])


if __name__ == "__main__":
    unittest.main()
