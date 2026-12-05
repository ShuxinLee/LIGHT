import unittest
from utils.behavior.startup_events import StartupTracker


def lane(green, front="v"):
    return {"green": green, "front": front, "features": [1., 0.], "queued": front is not None,
            "intersection_id": "j", "action_id": 1, "state": "G" if green else "r", "destinations": {":j"}}


class StartupTests(unittest.TestCase):
    def test_initial_green_not_onset(self):
        tracker = StartupTracker()
        self.assertEqual(tracker.observe(0., .5, {"in": lane(True)}, {"in": lane(True)}, {"v": "in"}, set()), [])
        self.assertFalse(tracker.pending)

    def test_empty_not_zero_latency(self):
        rows = StartupTracker().observe(1., 1.5, {"in": lane(False, None)}, {"in": lane(True)}, {}, set())
        self.assertEqual(rows[0]["termination"], "EMPTY_NOT_ZERO_LATENCY")
        self.assertIsNone(rows[0]["latency_interval"])

    def test_onset_interval_and_pre_features(self):
        tracker = StartupTracker()
        old = lane(False)
        tracker.observe(1., 1.5, {"in": old}, {"in": lane(True)}, {"v": "in"}, set())
        old["features"][0] = 999
        row = tracker.observe(1.5, 2., {"in": lane(True)}, {"in": lane(True)}, {"v": ":j"}, set())[0]
        self.assertEqual(row["latency_interval"], [0., 1.])
        self.assertEqual(row["pre_onset_features"], [1., 0.])

    def test_phase_change_not_crossing(self):
        tracker = StartupTracker()
        tracker.observe(1., 1.5, {"in": lane(False)}, {"in": lane(True)}, {"v": "in"}, set())
        row = tracker.observe(1.5, 2., {"in": lane(True)}, {"in": lane(False)}, {"v": ":j"}, set())[0]
        self.assertFalse(row["event"])
        self.assertEqual(row["observation_end"], 1.5)

    def test_physical_event_precedence(self):
        row = StartupTracker().observe(1., 1.5, {"in": lane(False)}, {"in": lane(True)}, {"v": ":j"}, {"v"})[0]
        self.assertEqual(row["termination"], "PHYSICAL_EVENT_CENSOR")

    def test_end_censor(self):
        tracker = StartupTracker()
        tracker.observe(1., 1.5, {"in": lane(False)}, {"in": lane(True)}, {"v": "in"}, set())
        self.assertEqual(tracker.close(1.5)[0]["termination"], "TRAJECTORY_END_CENSOR")
        self.assertFalse(tracker.pending)


if __name__ == "__main__":
    unittest.main()
