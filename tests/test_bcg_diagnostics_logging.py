import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from agent.bcg_ppo import BCGPPOAgent


class _Provider:
    def get_behavior(self, intersection_id, sim_time):
        return {
            "calm_share": 0.2,
            "neutral_share": 0.5,
            "aggressive_share": 0.3,
            "behavior_entropy": math.log(2.0),
            "total_trip_count": 12,
            "trip_count": 12,
            "time_bin": "2024-01-01 07:00:00",
            "mapped_grid_id": "1,2",
        }


class _World:
    intersection_ids = ["J1", "J2"]
    seed = 42
    behavior_provider = _Provider()
    behavior_perturbation_config = {
        "enabled": True,
        "mode": "confidence_zero",
        "seed": 42,
    }

    def get_current_time(self):
        return 0

    def get_behavior_observation_config(self):
        return {
            "behavior_data": {"enabled": True},
            "behavior_state": {"enabled": True},
            "behavior_perturbation": self.behavior_perturbation_config,
        }


class _FakeGraphAttention:
    last_attention = torch.tensor([[0.7, 0.3], [0.2, 0.8]], dtype=torch.float32)


class _FakeBackbone:
    graph_attention = _FakeGraphAttention()


class _FakeModule:
    last_diagnostics = {
        "gate_mean": 0.4,
        "gate_std": 0.1,
        "confidence_mean": 0.0,
        "attention_entropy": 0.5,
    }
    backbone = _FakeBackbone()


class _GraphAdapter:
    adjacency = torch.eye(2)


class _Intersection:
    current_phase_time = 12


class BCGDiagnosticsLoggingTest(unittest.TestCase):
    def test_diagnostics_csv_fields_are_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = object.__new__(BCGPPOAgent)
            agent.bcg_diagnostics_enabled = True
            agent.bcg_diagnostic_interval = 1
            agent.world = _World()
            agent.rank = 0
            agent.actor = _FakeModule()
            agent.critic = _FakeModule()
            agent.inter = _Intersection()
            agent.last_action = np.array([0])
            agent.graph_adapter = _GraphAdapter()
            agent._diagnostic_dir = lambda: Path(tmp)

            agent._write_diagnostics(None, None, np.array([1]), np.array([[0.25, 0.75]]))

            expected = {
                "gate_diagnostics.csv": ["gate_mean", "confidence", "p_calm"],
                "action_diagnostics.csv": ["selected_phase", "action_entropy"],
                "perturbation_diagnostics.csv": ["perturbation_mode", "is_perturbed"],
                "graph_attention_diagnostics.csv": ["attention_weight", "is_neighbor"],
            }
            for filename, columns in expected.items():
                path = Path(tmp) / filename
                self.assertTrue(path.exists(), filename)
                header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
                for column in columns:
                    self.assertIn(column, header)

            perturb_rows = (Path(tmp) / "perturbation_diagnostics.csv").read_text(encoding="utf-8")
            self.assertIn("confidence_zero", perturb_rows)
            self.assertIn("True", perturb_rows)


if __name__ == "__main__":
    unittest.main()
