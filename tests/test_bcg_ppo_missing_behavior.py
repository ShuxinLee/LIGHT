import math
import tempfile
import unittest
from pathlib import Path

import torch

from agent.behavior_modules import BCGActorCriticBackbone
from utils.behavior.behavior_provider import BehaviorProvider


class BCGPPOMissingBehaviorTest(unittest.TestCase):
    def test_provider_marks_missing_behavior_as_default_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            behavior_file = root / "behavior.csv"
            mapping_file = root / "mapping.csv"
            behavior_file.write_text(
                "grid_x,grid_y,time_bin,total_trip_count,calm_share,neutral_share,aggressive_share\n"
                "1,1,2024-01-01 00:00:00,1,1,0,0\n",
                encoding="utf-8",
            )
            mapping_file.write_text("intersection_id,grid_x,grid_y\nJ1,2,2\n", encoding="utf-8")
            provider = BehaviorProvider(str(behavior_file), str(mapping_file))

            result = provider.get_behavior("J1", "2024-01-01 00:00:00")

            self.assertTrue(result["is_default"])
            self.assertFalse(result["valid"])
            self.assertEqual(result["trip_count"], 0)
            self.assertAlmostEqual(result["behavior_entropy"], math.log(3.0))

    def test_backbone_can_run_without_behavior_state(self):
        backbone = BCGActorCriticBackbone(input_dim=8, behavior_dim=0)
        out = backbone(torch.randn(2, 8))

        self.assertEqual(out.shape[0], 2)
        self.assertEqual(backbone.last_diagnostics["confidence_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()

