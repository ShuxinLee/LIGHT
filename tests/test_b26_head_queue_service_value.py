import unittest
import xml.etree.ElementTree as ET

from scripts.audit_b26_head_queue_service_value import action_design, head_queue_features


class B26HeadQueueTests(unittest.TestCase):
    def test_head_queue_features_select_nearest_slow_vehicles(self):
        net = ET.fromstring(
            '<net><edge id="in"><lane id="in_0" length="100"/></edge>'
            '<connection from="in" fromLane="0" tl="J" linkIndex="0"/></net>'
        )
        record = {"target": "J", "phase_traffic": [{"count": 3}]}
        state = {"vehicles": {
            "calm": {"lane": "in_0", "position": 95.0, "speed": 0.0},
            "aggr": {"lane": "in_0", "position": 90.0, "speed": 1.0},
            "fast": {"lane": "in_0", "position": 85.0, "speed": 5.0},
        }}
        types = {"calm": "behavior_calm", "aggr": "behavior_aggressive", "fast": "behavior_neutral"}
        features, summary = head_queue_features(record, 0, state, net, {"J": {"0": "G"}}, types)
        self.assertEqual(summary["selected_count"], 2)
        self.assertEqual(summary["leader_count"], 1)
        self.assertEqual(features[0], 1.0)
        self.assertEqual(features[4], 0.5)

    def test_equal_action_design_dimension(self):
        phase = {"queue": 1, "count": 2, "mean_speed": 3, "downstream_count": 4}
        record = {
            "phase_traffic": [dict(phase) for _ in range(4)],
            "current_phase": 1,
            "history": {"available_fraction": 1, "sample_count": 2, "span": 3},
        }
        traffic = action_design(record, 2, None)
        behavior = action_design(record, 2, [0.1] * 6)
        self.assertEqual(len(traffic), 120)
        self.assertEqual(len(behavior), 120)
        self.assertEqual(traffic[:60], behavior[:60])


if __name__ == "__main__":
    unittest.main()
