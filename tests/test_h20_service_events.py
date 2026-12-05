"""Measurement tests; no simulator needed."""
import unittest
from utils.behavior.service_events import classify_transition


class CrossingTests(unittest.TestCase):
    def test_connected_internal_lane(self):
        self.assertEqual(classify_transition("in_0", ":node_0", {":node_0", "out_0"}, False), "crossing")

    def test_lane_change_is_not_discharge(self):
        self.assertEqual(classify_transition("in_0", "in_1", {":node_0", "out_0"}, False), "lane_change_or_unknown")

    def test_disappearance_is_not_discharge(self):
        self.assertEqual(classify_transition("in_0", None, {"out_0"}, False), "disappeared_censored")

    def test_teleport_overrides_lane_match(self):
        self.assertEqual(classify_transition("in_0", "out_0", {"out_0"}, True), "teleport_excluded")

    def test_staying(self):
        self.assertEqual(classify_transition("in_0", "in_0", {"out_0"}, False), "stayed")


if __name__ == "__main__":
    unittest.main()
