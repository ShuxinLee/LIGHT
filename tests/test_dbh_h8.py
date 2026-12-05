import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from agent.ppo import PPOActor, PPOCritic, _RolloutBuffer
from agent.shared_dbh_critic_ppo import (
    ControlOnlyPPOActor,
    CriticOnlyFiLMPPOCritic,
    SharedDBHCriticFiLMPPOAgent,
)
from common.utils import load_config
from scripts.run_dbh_h8_jobs import build_jobs


ROOT = Path(__file__).resolve().parents[1]


def copy_control_weights(source, destination) -> None:
    for name in ("fc1", "fc2", "out"):
        getattr(destination, name).load_state_dict(getattr(source, name).state_dict())


class H8CriticMechanismTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(37)
        self.baseline_actor = PPOActor(4, 2, 8, 8)
        self.baseline_critic = PPOCritic(4, 8, 8)
        self.actor = ControlOnlyPPOActor(4, 6, 2, 8, 8)
        self.critic = CriticOnlyFiLMPPOCritic(4, 6, 8, 8, 0.25)
        copy_control_weights(self.baseline_actor, self.actor)
        copy_control_weights(self.baseline_critic, self.critic)
        self.control = torch.randn(7, 4)
        self.behavior = torch.randn(7, 6)
        self.behavior[:, 4] = torch.linspace(0.0, 1.0, 7)
        self.behavior[:, 5] = (self.behavior[:, 4] > 0).float()

    def test_actor_is_exact_h4_and_behavior_independent(self) -> None:
        first = torch.cat([self.control, self.behavior], dim=1)
        altered_behavior = torch.randn_like(self.behavior)
        altered_behavior[:, 4:] = 1.0
        second = torch.cat([self.control, altered_behavior], dim=1)
        expected = self.baseline_actor(self.control)
        torch.testing.assert_close(self.actor(first), expected, rtol=0.0, atol=0.0)
        torch.testing.assert_close(self.actor(second), expected, rtol=0.0, atol=0.0)

    def test_zero_initialized_critic_matches_h4_for_every_context(self) -> None:
        full = torch.cat([self.control, self.behavior], dim=1)
        torch.testing.assert_close(
            self.critic(full), self.baseline_critic(self.control), rtol=0.0, atol=0.0
        )

    def test_zero_reliability_is_exact_fallback_after_film_changes(self) -> None:
        with torch.no_grad():
            self.critic.film.weight.fill_(0.3)
            self.critic.film.bias.fill_(0.1)
        fallback_behavior = self.behavior.clone()
        fallback_behavior[:, 4] = 0.0
        fallback_behavior[:, 5] = 0.0
        full = torch.cat([self.control, fallback_behavior], dim=1)
        torch.testing.assert_close(
            self.critic(full), self.baseline_critic(self.control), rtol=0.0, atol=0.0
        )
        self.assertEqual(
            self.critic.last_diagnostics["fallback_value_shift_abs_max"], 0.0
        )

    def test_observed_context_updates_only_critic_behavior_path(self) -> None:
        actor_before = [parameter.detach().clone() for parameter in self.actor.parameters()]
        for parameter in (
            *self.critic.fc1.parameters(),
            *self.critic.fc2.parameters(),
            *self.critic.out.parameters(),
        ):
            parameter.requires_grad_(False)
        optimizer = torch.optim.SGD(
            list(self.critic.behavior_encoder.parameters())
            + list(self.critic.film.parameters()),
            lr=0.1,
        )
        full = torch.cat([self.control, self.behavior], dim=1)
        target = self.baseline_critic(self.control).detach() + 1.0
        loss = torch.mean((self.critic(full) - target) ** 2)
        optimizer.zero_grad()
        loss.backward()
        self.assertGreater(float(self.critic.film.weight.grad.abs().sum()), 0.0)
        self.assertTrue(all(parameter.grad is None for parameter in self.actor.parameters()))
        optimizer.step()
        _ = self.critic(full)
        self.assertGreater(
            self.critic.last_diagnostics["observed_value_shift_abs_mean"], 0.0
        )
        for before, after in zip(actor_before, self.actor.parameters()):
            torch.testing.assert_close(before, after, rtol=0.0, atol=0.0)


class H8SharingTest(unittest.TestCase):
    @staticmethod
    def make_agent(rank: int) -> SharedDBHCriticFiLMPPOAgent:
        agent = SharedDBHCriticFiLMPPOAgent.__new__(SharedDBHCriticFiLMPPOAgent)
        agent.rank = rank
        agent.actor = ControlOnlyPPOActor(4, 6, 2, 8, 8)
        agent.critic = CriticOnlyFiLMPPOCritic(4, 6, 8, 8, 0.25)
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

    def test_linking_shares_networks_but_not_rollout_buffers(self) -> None:
        leader = self.make_agent(0)
        follower = self.make_agent(1)
        leader.link_agents([leader, follower])
        self.assertIs(leader.actor, follower.actor)
        self.assertIs(leader.critic, follower.critic)
        self.assertIs(leader.actor_opt, follower.actor_opt)
        self.assertIsNot(leader.buffer, follower.buffer)


class H8ConfigAndMatrixTest(unittest.TestCase):
    CONFIGS = {
        "smoke_redesign_h8_shared_ppo_lc": (1, False),
        "smoke_redesign_h8_shared_dbh_critic_film_ppo": (1, True),
        "exp_redesign_h8_shared_ppo_lc": (50, False),
        "exp_redesign_h8_shared_dbh_critic_film_ppo": (50, True),
        "confirm_redesign_h8_shared_ppo_lc": (200, False),
        "confirm_redesign_h8_shared_dbh_critic_film_ppo": (200, True),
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
                redesign = config["redesign_h8"]
                self.assertTrue(redesign["parameter_sharing"])
                self.assertFalse(redesign["future_data_allowed"])
                self.assertFalse(redesign["objective_changed"])
                self.assertFalse(redesign["action_changed"])
                self.assertFalse(redesign["reward_changed"])
                self.assertFalse(redesign["route_changed"])
                self.assertFalse(redesign["actor_behavior_path"])
                if behavior_state:
                    self.assertEqual(config["model"]["film_scale"], 0.25)
                    self.assertTrue(redesign["critic_behavior_path"])
                else:
                    self.assertFalse(redesign["critic_behavior_path"])

    def test_frozen_job_matrices(self) -> None:
        smoke, _ = build_jobs(ROOT, "smoke")
        screen, _ = build_jobs(ROOT, "screen")
        confirm, _ = build_jobs(ROOT, "confirm")
        self.assertEqual(len(smoke), 2)
        self.assertEqual(len(screen), 6)
        self.assertEqual(len(confirm), 6)
        self.assertEqual({int(row["seed"]) for row in screen}, {151, 152, 153})
        self.assertEqual({int(row["seed"]) for row in confirm}, {161, 162, 163})
        self.assertEqual(
            {row["method"] for row in screen},
            {"Shared-PPO-LC", "Shared-DBH-Critic-FiLM-PPO"},
        )
        for rows in (smoke, screen, confirm):
            for field in ("run_name", "prefix", "output_dir", "log_path"):
                values = [row[field] for row in rows]
                self.assertEqual(len(values), len(set(values)))


if __name__ == "__main__":
    unittest.main()

