import unittest

import torch

from agent.behavior_modules import compute_behavior_confidence


class BehaviorConfidenceTest(unittest.TestCase):
    def test_uniform_behavior_has_low_confidence(self):
        behavior = torch.tensor([[1 / 3, 1 / 3, 1 / 3, 1.0]], dtype=torch.float32)
        confidence = compute_behavior_confidence(behavior)

        self.assertEqual(confidence.shape, (1, 1))
        self.assertAlmostEqual(float(confidence.item()), 0.0, places=6)

    def test_concentrated_behavior_has_high_confidence(self):
        behavior = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        confidence = compute_behavior_confidence(behavior)

        self.assertGreater(float(confidence.item()), 0.99)

    def test_trip_count_downweights_sparse_behavior(self):
        behavior = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        low = compute_behavior_confidence(behavior, trip_count=torch.tensor([1.0]), max_trip_count=10)
        high = compute_behavior_confidence(behavior, trip_count=torch.tensor([10.0]), max_trip_count=10)

        self.assertLess(float(low.item()), float(high.item()))
        self.assertAlmostEqual(float(high.item()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()

