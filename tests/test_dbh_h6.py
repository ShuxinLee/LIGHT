import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from agent.dbh_ppo_v2 import LaneCountFiLMPPOActor, LaneCountFiLMPPOCritic
from agent.ppo import PPOActor, PPOCritic, _RolloutBuffer
from agent.shared_dbh_ppo import SharedDBHFiLMPPOAgent
from common.utils import load_config
from scripts.run_dbh_h6_jobs import build_jobs


ROOT = Path(__file__).resolve().parents[1]


class H6InitializationAndSharingTest(unittest.TestCase):
    def test_identity_film_matches_frozen_control_policy(self) -> None:
        torch.manual_seed(17)
        baseline_actor = PPOActor(4, 2, 8, 8)
        baseline_critic = PPOCritic(4, 8, 8)
        candidate_actor = LaneCountFiLMPPOActor(4, 6, 2, 8, 8, 0.25)
        candidate_critic = LaneCountFiLMPPOCritic(4, 6, 8, 8, 0.25)
        for name in ("fc1", "fc2", "out"):
            getattr(candidate_actor, name).load_state_dict(
                getattr(baseline_actor, name).state_dict()
            )
            getattr(candidate_critic, name).load_state_dict(
                getattr(baseline_critic, name).state_dict()
            )
        control = torch.randn(5, 4)
        behavior = torch.randn(5, 6)
        behavior[:, 4] = torch.linspace(0.0, 1.0, 5)
        full = torch.cat([control, behavior], dim=1)
        torch.testing.assert_close(candidate_actor(full), baseline_actor(control))
        torch.testing.assert_close(candidate_critic(full), baseline_critic(control))

    @staticmethod
    def make_agent(rank: int) -> SharedDBHFiLMPPOAgent:
        agent = SharedDBHFiLMPPOAgent.__new__(SharedDBHFiLMPPOAgent)
        agent.rank = rank
        agent.actor = LaneCountFiLMPPOActor(4, 6, 2, 8, 8, 0.25)
        agent.critic = LaneCountFiLMPPOCritic(4, 6, 8, 8, 0.25)
        agent.actor_opt = torch.optim.Adam(agent.actor.parameters(), lr=1e-3)
        agent.critic_opt = torch.optim.Adam(agent.critic.parameters(), lr=1e-3)
        agent.buffer = _RolloutBuffer(2)
        agent.ob_length = 10
        agent.action_space = SimpleNamespace(n=2)
        agent.update_interval = 2
        agent.device = torch.device("cpu")
        agent.control_dim = 4
        agent.behavior_dim = 6
        agent.world = SimpleNamespace(
            only_signal_control=True, disable_route_guidance=True
        )
        agent._shared_leader = agent
        agent._linked_agents = [agent]
        agent._shared_link_complete = False
        return agent

    def test_linking_shares_film_networks_but_not_buffers(self) -> None:
        leader = self.make_agent(0)
        follower = self.make_agent(1)
        leader.link_agents([leader, follower])
        self.assertIs(leader.actor, follower.actor)
        self.assertIs(leader.critic, follower.critic)
        self.assertIsNot(leader.buffer, follower.buffer)


class H6ConfigAndMatrixTest(unittest.TestCase):
    CONFIGS = {
        "smoke_redesign_h6_shared_ppo_lc": (1, False),
        "smoke_redesign_h6_shared_dbh_film_ppo": (1, True),
        "exp_redesign_h6_shared_ppo_lc": (50, False),
        "exp_redesign_h6_shared_dbh_film_ppo": (50, True),
        "confirm_redesign_h6_shared_ppo_lc": (200, False),
        "confirm_redesign_h6_shared_dbh_film_ppo": (200, True),
    }

    def test_configs_preserve_frozen_boundaries(self) -> None:
        for config_name, (episodes, behavior_state) in self.CONFIGS.items():
            with self.subTest(config=config_name):
                config, _, duplicate_errors = load_config(
                    str(ROOT / "configs" / "tsc" / f"{config_name}.yml")
                )
                self.assertEqual(duplicate_errors, [])
                world = config["world"]
                self.assertTrue(world["only_signal_control"])
                self.assertTrue(world["disable_route_guidance"])
                self.assertTrue(world["disable_reroute"])
                self.assertTrue(world["disable_dynamic_assignment"])
                self.assertFalse(world["behavior_reward"]["enabled"])
                self.assertEqual(world["behavior_state"]["enabled"], behavior_state)
                self.assertEqual(config["trainer"]["episodes"], episodes)
                self.assertTrue(config["redesign_h6"]["parameter_sharing"])

    def test_frozen_job_matrices(self) -> None:
        smoke, _ = build_jobs(ROOT, "smoke")
        screen, _ = build_jobs(ROOT, "screen")
        confirm, _ = build_jobs(ROOT, "confirm")
        self.assertEqual(len(smoke), 2)
        self.assertEqual(len(screen), 6)
        self.assertEqual(len(confirm), 6)
        self.assertEqual({int(row["seed"]) for row in screen}, {111, 112, 113})
        self.assertEqual({int(row["seed"]) for row in confirm}, {121, 122, 123})
        self.assertEqual(
            {row["method"] for row in screen},
            {"Shared-PPO-LC", "Shared-DBH-FiLM-PPO"},
        )


if __name__ == "__main__":
    unittest.main()
