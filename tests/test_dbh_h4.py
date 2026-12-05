import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from agent.ppo import PPOActor, PPOCritic, _RolloutBuffer
from agent.shared_ppo import SharedPPOAgent, trajectory_gae
from common.utils import load_config
from scripts.run_dbh_h4_jobs import build_jobs


ROOT = Path(__file__).resolve().parents[1]


class H4TrajectoryBoundaryTest(unittest.TestCase):
    def test_second_intersection_does_not_change_first_gae(self) -> None:
        zeros = torch.zeros(2)
        first_advantage, _ = trajectory_gae(
            torch.tensor([0.0, 1.0]),
            torch.tensor([0.0, 1.0]),
            zeros,
            zeros,
            gamma=0.99,
            gae_lambda=0.95,
        )
        second_advantage, _ = trajectory_gae(
            torch.tensor([100.0, 100.0]),
            torch.tensor([0.0, 1.0]),
            zeros,
            zeros,
            gamma=0.99,
            gae_lambda=0.95,
        )
        repeated_first, _ = trajectory_gae(
            torch.tensor([0.0, 1.0]),
            torch.tensor([0.0, 1.0]),
            zeros,
            zeros,
            gamma=0.99,
            gae_lambda=0.95,
        )
        torch.testing.assert_close(first_advantage, repeated_first)
        self.assertFalse(torch.equal(first_advantage, second_advantage))


class H4ParameterLinkTest(unittest.TestCase):
    @staticmethod
    def make_agent(rank: int) -> SharedPPOAgent:
        agent = SharedPPOAgent.__new__(SharedPPOAgent)
        agent.rank = rank
        agent.actor = PPOActor(4, 2, 8, 8)
        agent.critic = PPOCritic(4, 8, 8)
        agent.actor_opt = torch.optim.Adam(agent.actor.parameters(), lr=1e-3)
        agent.critic_opt = torch.optim.Adam(agent.critic.parameters(), lr=1e-3)
        agent.buffer = _RolloutBuffer(2)
        agent.ob_length = 4
        agent.action_space = SimpleNamespace(n=2)
        agent.update_interval = 2
        agent.device = torch.device("cpu")
        agent.epsilon = 0.0
        agent.epsilon_min = 0.0
        agent.epsilon_decay = 1.0
        agent.gamma = 0.99
        agent.gae_lambda = 0.95
        agent.batch_size = 4
        agent.ppo_epochs = 1
        agent.clip_range = 0.2
        agent.entropy_coef = 0.01
        agent.value_coef = 0.5
        agent.grad_clip = 0.5
        agent._shared_leader = agent
        agent._linked_agents = [agent]
        agent._shared_link_complete = False
        return agent

    def test_linking_shares_networks_but_not_rollout_buffers(self) -> None:
        leader = self.make_agent(0)
        follower = self.make_agent(1)
        leader.link_agents([leader, follower])
        self.assertIs(leader.actor, follower.actor)
        self.assertIs(leader.critic, follower.critic)
        self.assertIs(leader.actor_opt, follower.actor_opt)
        self.assertIsNot(leader.buffer, follower.buffer)
        self.assertIs(follower._shared_leader, leader)

    def test_leader_trains_on_pooled_separate_rollouts(self) -> None:
        leader = self.make_agent(0)
        follower = self.make_agent(1)
        leader.link_agents([leader, follower])
        for agent, reward_offset in ((leader, 0.0), (follower, 1.0)):
            for step in range(2):
                state = torch.tensor([step, agent.rank, 0.5, 1.0]).numpy()
                next_state = state + 0.1
                agent.buffer.add(
                    state,
                    step % 2,
                    -0.693147,
                    reward_offset + step + 1.0,
                    step == 1,
                    next_state,
                )
        before = [parameter.detach().clone() for parameter in leader.actor.parameters()]
        loss = leader.train()
        self.assertIsInstance(loss, float)
        self.assertEqual(len(leader.buffer), 0)
        self.assertEqual(len(follower.buffer), 0)
        self.assertTrue(
            any(
                not torch.equal(old, new.detach())
                for old, new in zip(before, leader.actor.parameters())
            )
        )
        self.assertEqual(follower.train(), 0.0)


class H4ConfigAndMatrixTest(unittest.TestCase):
    CONFIGS = {
        "smoke_redesign_h4_ppo_lc": (1, "smoke_redesign_h4_ppo_lc", False),
        "smoke_redesign_h4_shared_ppo_lc": (
            1,
            "smoke_redesign_h4_shared_ppo_lc",
            True,
        ),
        "exp_redesign_h4_ppo_lc": (50, "exp_redesign_h4_ppo_lc", False),
        "exp_redesign_h4_shared_ppo_lc": (
            50,
            "exp_redesign_h4_shared_ppo_lc",
            True,
        ),
        "confirm_redesign_h4_ppo_lc": (
            200,
            "confirm_redesign_h4_ppo_lc",
            False,
        ),
        "confirm_redesign_h4_shared_ppo_lc": (
            200,
            "confirm_redesign_h4_shared_ppo_lc",
            True,
        ),
    }

    def test_configs_preserve_frozen_boundaries(self) -> None:
        for config_name, (episodes, model_name, shared) in self.CONFIGS.items():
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
                self.assertFalse(world["behavior_state"]["enabled"])
                self.assertEqual(config["model"]["name"], model_name)
                self.assertEqual(config["trainer"]["episodes"], episodes)
                self.assertEqual(config["redesign_h4"]["parameter_sharing"], shared)

    def test_frozen_job_matrices(self) -> None:
        smoke, _ = build_jobs(ROOT, "smoke")
        screen, _ = build_jobs(ROOT, "screen")
        confirm, _ = build_jobs(ROOT, "confirm")
        self.assertEqual(len(smoke), 2)
        self.assertEqual(len(screen), 6)
        self.assertEqual(len(confirm), 6)
        self.assertEqual({int(row["seed"]) for row in screen}, {91, 92, 93})
        self.assertEqual({int(row["seed"]) for row in confirm}, {101, 102, 103})
        self.assertEqual({row["method"] for row in screen}, {"PPO-LC", "Shared-PPO-LC"})


if __name__ == "__main__":
    unittest.main()
