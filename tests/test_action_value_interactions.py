import copy
import unittest
from utils.behavior.action_value_interactions import build_action_design


class InteractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = dict(decision_time=300, traffic_timestamp=300, history_timestamp=299,
            current_phase=0, phase_traffic=[dict(queue=1, count=2, mean_speed=3,
            downstream_count=1) for _ in range(4)], history=dict(available_fraction=.5,
            sample_count=10, span=5, accel_mean=.1, accel_std=.2, deceleration_share=.3))

    def test_action_specific_history_changes_preference(self) -> None:
        other = copy.deepcopy(self.record)
        other['history']['accel_mean'] = -.1
        # Block position24 is acceleration mean; opposite action weights.
        weights = [0.] * 120
        weights[24], weights[54] = 1., -1.
        def difference(record: dict, history: bool) -> float:
            scores = [sum(w*x for w, x in zip(weights, build_action_design(record, a, history)))
                      for a in (0, 1)]
            return scores[0] - scores[1]
        self.assertGreater(difference(self.record, True), 0)
        self.assertLess(difference(other, True), 0)
        self.assertEqual(difference(other, False), 0)

    def test_layout(self) -> None:
        for a in range(4):
            x = build_action_design(self.record, a, True)
            self.assertEqual(len(x), 120)
            self.assertEqual(x[a*30], 1)
            self.assertTrue(all(v == 0 for i, v in enumerate(x) if i//30 != a))

    def test_future_rejected(self) -> None:
        self.record['history_timestamp'] = 301
        with self.assertRaises(ValueError):
            build_action_design(self.record, 0, True)


if __name__ == '__main__':
    unittest.main()
