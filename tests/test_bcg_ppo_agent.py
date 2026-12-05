import unittest
from argparse import Namespace

import torch

import agent  # noqa: F401 - registers models
from agent.bcg_ppo import BCGPPOActor, BCGPPOCritic
from common.registry import Registry
from utils.logger import build_config


class BCGPPOAgentTest(unittest.TestCase):
    def test_actor_and_critic_output_shapes(self):
        actor = BCGPPOActor(input_dim=20, act_dim=5, behavior_dim=4)
        critic = BCGPPOCritic(input_dim=20, behavior_dim=4)
        obs = torch.randn(7, 20)

        logits = actor(obs)
        values = critic(obs)

        self.assertEqual(logits.shape, (7, 5))
        self.assertEqual(values.shape, (7, 1))
        self.assertIn("confidence_mean", actor.last_diagnostics)

    def test_registry_contains_bcg_aliases(self):
        self.assertIn("bcg_ppo", Registry.mapping["model_mapping"])
        self.assertIn("behavior_confidence_gated_ppo", Registry.mapping["model_mapping"])
        self.assertIn("exp_bcg_06_bcg_ppo_full", Registry.mapping["model_mapping"])

    def test_bcg_config_loads(self):
        args = Namespace(
            task="tsc",
            agent="exp_bcg_06_bcg_ppo_full",
            world="sumo",
            network="changsha4x4",
            prefix="",
            seed=None,
            debug=True,
            interface="libsumo",
            delay_type="apx",
            thread_num=1,
            ngpu="0",
            dataset="onfly",
        )

        config, _ = build_config(args)

        self.assertEqual(config["model"]["name"], "bcg_ppo")
        self.assertTrue(config["world"]["only_signal_control"])
        self.assertTrue(config["world"]["disable_route_guidance"])
        self.assertTrue(config["world"]["behavior_state"]["enabled"])
        self.assertFalse(config["world"]["behavior_reward"]["enabled"])

    def test_no_route_guidance_calls_in_bcg_agent(self):
        from pathlib import Path

        source = (Path(__file__).resolve().parents[1] / "agent" / "bcg_ppo.py").read_text(
            encoding="utf-8"
        )

        self.assertNotIn("setRoute(", source)
        self.assertNotIn("rerouteTraveltime(", source)
        self.assertNotIn("changeTarget(", source)


if __name__ == "__main__":
    unittest.main()

