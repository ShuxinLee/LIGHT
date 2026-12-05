import importlib.util
import sys
import unittest
import warnings
from argparse import Namespace
from pathlib import Path

import torch
from torch import nn

from common.registry import Registry
from utils.logger import build_config


ROOT = Path(__file__).resolve().parents[1]


def load_bha_ddqn_module():
    module_name = "bha_ddqn_under_test"
    if module_name in sys.modules:
        return sys.modules[module_name]
    module_path = ROOT / "agent" / "bha_ddqn.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class FixedQNet(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.tensor(values, dtype=torch.float32)

    def forward(self, x, train=True):
        return self.values[: x.shape[0]]


class FakeWorld:
    def __init__(self, behavior_enabled):
        self.behavior_enabled = behavior_enabled

    def is_behavior_state_enabled(self):
        return self.behavior_enabled


class BHADDQNTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_bha_ddqn_module()

    def test_network_accepts_observation_with_behavior_tail(self):
        net = self.module.BHADDQNNet(input_dim=16, output_dim=4, behavior_dim=4)
        obs = torch.zeros(1, 16)

        q_values = net(obs)

        self.assertEqual(q_values.shape, (1, 4))

    def test_output_q_value_dimension_equals_action_dim(self):
        action_dim = 7
        net = self.module.BHADDQNNet(input_dim=20, output_dim=action_dim, behavior_dim=4)

        q_values = net(torch.zeros(3, 20))

        self.assertEqual(q_values.shape[-1], action_dim)

    def test_behavior_dim_splits_traffic_and_behavior_observations(self):
        obs = torch.arange(18, dtype=torch.float32).reshape(2, 9)

        traffic_obs, behavior_obs = self.module.split_behavior_observation(obs, 4)

        self.assertEqual(traffic_obs.shape, (2, 5))
        self.assertEqual(behavior_obs.shape, (2, 4))
        torch.testing.assert_close(behavior_obs[0], torch.tensor([5.0, 6.0, 7.0, 8.0]))

    def test_batch_forward_runs(self):
        net = self.module.BHADDQNNet(
            input_dim=14,
            output_dim=3,
            behavior_dim=4,
            hidden_size=32,
            behavior_hidden_size=8,
        )

        q_values = net(torch.randn(8, 14))

        self.assertEqual(q_values.shape, (8, 3))

    def test_behavior_state_disabled_warns_and_uses_plain_input(self):
        agent = object.__new__(self.module.BHADDQNAgent)
        agent.world = FakeWorld(behavior_enabled=False)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            behavior_dim = agent._resolve_behavior_dim({"behavior_dim": 4})

        self.assertEqual(behavior_dim, 0)
        self.assertTrue(
            any("behavior_state.enabled=false" in str(item.message) for item in caught)
        )

    def test_double_dqn_target_shape_and_values(self):
        online = FixedQNet([[1.0, 3.0, 2.0], [5.0, 1.0, 0.0]])
        target = FixedQNet([[10.0, 30.0, 20.0], [50.0, 10.0, 0.0]])
        next_states = torch.zeros(2, 5)
        rewards = torch.tensor([1.0, 2.0])
        dones = torch.tensor([0.0, 1.0])

        ddqn_target = self.module.compute_double_dqn_target(
            online, target, next_states, rewards, dones, gamma=0.5
        )

        self.assertEqual(ddqn_target.shape, (2,))
        torch.testing.assert_close(ddqn_target, torch.tensor([16.0, 2.0]))

    def test_algorithm_is_registered(self):
        self.assertIn("bha_ddqn", Registry.mapping["model_mapping"])
        self.assertIn("behavior_signal_bha_ddqn", Registry.mapping["model_mapping"])

    def test_behavior_signal_bha_ddqn_config_loads(self):
        args = Namespace(
            task="tsc",
            agent="behavior_signal_bha_ddqn",
            world="sumo",
            network="sumo4x4",
            prefix="",
            seed=None,
            debug=True,
            interface="libsumo",
            delay_type="apx",
            thread_num=4,
            ngpu="0",
            dataset="onfly",
        )

        config, _ = build_config(args)

        self.assertEqual(config["model"]["name"], "bha_ddqn")
        self.assertEqual(config["model"]["behavior_dim"], 4)
        self.assertTrue(config["world"]["behavior_state"]["enabled"])
        self.assertTrue(config["world"]["behavior_reward"]["enabled"])

    def test_original_dqn_config_still_loads(self):
        args = Namespace(
            task="tsc",
            agent="dqn",
            world="sumo",
            network="sumo4x4",
            prefix="",
            seed=None,
            debug=True,
            interface="libsumo",
            delay_type="apx",
            thread_num=4,
            ngpu="0",
            dataset="onfly",
        )

        config, _ = build_config(args)

        self.assertEqual(config["model"]["name"], "dqn")
        self.assertNotEqual(config["model"]["name"], "bha_ddqn")

    def test_action_space_source_remains_signal_phase_control(self):
        source = (ROOT / "agent" / "bha_ddqn.py").read_text(encoding="utf-8")

        self.assertIn("gym.spaces.Discrete(len(self.world.id2intersection[inter_id].phases))", source)
        self.assertNotIn("setRoute(", source)
        self.assertNotIn("rerouteTraveltime(", source)
        self.assertNotIn("changeTarget(", source)


if __name__ == "__main__":
    unittest.main()
