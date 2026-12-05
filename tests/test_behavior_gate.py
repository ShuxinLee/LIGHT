import unittest

import torch

from agent.behavior_modules import BehaviorConfidenceFusion


class BehaviorGateTest(unittest.TestCase):
    def test_gate_fusion_shape_and_diagnostics(self):
        fusion = BehaviorConfidenceFusion(traffic_dim=16, behavior_dim=8, fused_dim=16)
        traffic = torch.randn(4, 16)
        behavior = torch.randn(4, 8)
        confidence = torch.full((4, 1), 0.5)

        fused = fusion(traffic, behavior, confidence)

        self.assertEqual(fused.shape, (4, 16))
        for key in (
            "gate_mean",
            "gate_std",
            "confidence_mean",
            "confidence_min",
            "confidence_max",
            "behavior_embedding_norm",
            "traffic_embedding_norm",
            "fusion_delta_norm",
        ):
            self.assertIn(key, fusion.last_diagnostics)


if __name__ == "__main__":
    unittest.main()

