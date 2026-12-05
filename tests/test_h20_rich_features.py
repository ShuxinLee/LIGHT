import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch
from utils.behavior.rich_service_landmarks import RichServiceLandmarkCollector


class RichTests(unittest.TestCase):
    @patch("utils.behavior.service_landmarks.ServiceLandmarkCollector.before_step")
    def test_past_window_and_feature_shape(self, unused):
        obj = RichServiceLandmarkCollector.__new__(RichServiceLandmarkCollector)
        obj.before_time = 40.
        obj.history = {"v": deque([(0., 999.), (20., -1.)]), "gone": deque([(20., 1.)])}
        obj.links = {"in": {"destinations": {":i", "out"}}}
        obj.pending = {"v": {"start": 40., "incoming_lane": "in", "distance_before": 5., "speed_before": 2., "lane_count_before": 3, "queue_before": 1}}
        obj.world = SimpleNamespace(eng=SimpleNamespace(
            vehicle=SimpleNamespace(getIDList=lambda: ["v"], getAcceleration=lambda v: 1., getLeader=lambda v,d: None),
            lane=SimpleNamespace(getMaxSpeed=lambda l: 13., getLastStepVehicleNumber=lambda l: 4,
                                 getLastStepOccupancy=lambda l: 10.)))
        obj.before_step()
        row = obj.pending["v"]
        self.assertEqual(len(row["rich_features"]), 10)
        self.assertEqual(row["history_features"], [0., 1., .5])
        self.assertEqual(row["history_span"], 20.)
        self.assertNotIn("gone", obj.history)


if __name__ == "__main__":
    unittest.main()
