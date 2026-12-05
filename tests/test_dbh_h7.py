import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from agent.ppo import PPOActor, PPOCritic, _RolloutBuffer
from agent.shared_dbh_logit_ppo import (
    BehaviorLogitResidualPPOActor,
    ControlOnlyPPOCritic,
    SharedDBHLogitResidualPPOAgent,
)
from common.utils import load_config
from scripts.run_dbh_h7_jobs import build_jobs


ROOT = Path(__file__).resolve().parents[1]


def copy_control_weights(source, destination) -> None:
    for name in ("fc1", "fc2", "out"):
        getattr(destination, name).load_state_dict(getattr(source, name).state_dict())


class H7ResidualMechanismTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(29)
        self.baseline_actor = PPOActor(4, 2, 8, 8)
        self.baseline_critic = PPOCritic(4, 8, 8)
        self.actor = BehaviorLogitResidualPPOActor(4, 6, 2, 8, 8, 32)
        self.critic = ControlOnlyPPOCritic(4, 6, 8, 8)
        copy_control_weights(self.baseline_actor, self.actor)
        copy_control_weights(self.baseline_critic, self.critic)
        self.control = torch.randn(5, 4)
        self.behavior = torch.randn(5, 6)
        self.behavior[:, 4] = torch.linspace(0.0, 1.0, 5)
        self.behavior[:, 5] = (self.behavior[:, 4] > 0).float()

    def test_zero_initialization_matches_h4_for_every_context(self) -> None:
        full = torch.cat([self.control, self.behavior], dim=1)
        torch.testing.assert_close(self.actor(full), self.baseline_actor(self.control))
        torch.testing.assert_close(self.critic(full), self.baseline_critic(self.control))

    def test_zero_reliability_is_exact_fallback_after_residual_changes(self) -> None:
        with torch.no_grad():
            self.actor.residual_out.weight.fill_(0.4)
            self.actor.residual_out.bias.fill_(0.2)
        fallback_behavior = self.behavior.clone()
        fallback_behavior[:, 4] = 0.0
        fallback_behavior[:, 5] = 0.0
        full = torch.cat([self.control, fallback_behavior], dim=1)
        torch.testing.assert_close(self.actor(full), self.baseline_actor(self.control))
        self.assertEqual(self.actor.last_diagnostics["fallback_residual_abs_max"], 0.0)

    def test_observed_context_learns_nonzero_residual(self) -> None:
        for parameter in (
            *self.actor.fc1.parameters(),
            *self.actor.fc2.parameters(),
            *self.actor.out.parameters(),
        ):
            parameter.requires_grad_(False)
        optimizer = torch.optim.SGD(
            list(self.actor.residual_in.parameters())
            + list(self.actor.residual_out.parameters()),
            lr=0.1,
        )
        full = torch.cat([self.control, self.behavior], dim=1)
        target = self.baseline_actor(self.control).detach() + 1.0
        loss = torch.mean((self.actor(full) - target) ** 2)
        optimizer.zero_grad()
        loss.backward()
        self.assertGreater(float(self.actor.residual_out.weight.grad.abs().sum()), 0.0)
        optimizer.step()
        _ = self.actor(full)
        self.assertGreater(
            self.actor.last_diagnostics["observed_residual_abs_mean"], 0.0
        )

    def test_critic_is_independent_of_behavior_context(self) -> None:
        first = torch.cat([self.control, self.behavior], dim=1)
        altered = self.behavior.clone()
        altered[:, :4] = torch.randn_like(altered[:, :4]) * 10.0
        altered[:, 4:] = 1.0
        second = torch.cat([self.control, altered], dim=1)
        torch.testing.assert_close(self.critic(first), self.critic(second))


class H7SharingTest(unittest.TestCase):
    @staticmethod
    def make_agent(rank: int) -> SharedDBHLogitResidualPPOAgent:
        agent = SharedDBHLogitResidualPPOAgent.__new__(
            SharedDBHLogitResidualPPOAgent
        )
        agent.rank = rank
        agent.actor = BehaviorLogitResidualPPOActor(4, 6, 2, 8, 8, 32)
        agent.critic = ControlOnlyPPOCritic(4, 6, 8, 8)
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


class H7ConfigAndMatrixTest(unittest.TestCase):
    CONFIGS = {
        "smoke_redesign_h7_shared_ppo_lc": (1, False),
        "smoke_redesign_h7_shared_dbh_logit_residual_ppo": (1, True),
        "exp_redesign_h7_shared_ppo_lc": (50, False),
        "exp_redesign_h7_shared_dbh_logit_residual_ppo": (50, True),
        "confirm_redesign_h7_shared_ppo_lc": (200, False),
        "confirm_redesign_h7_shared_dbh_logit_residual_ppo": (200, True),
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
                self.assertTrue(config["redesign_h7"]["parameter_sharing"])
                self.assertFalse(config["redesign_h7"]["objective_changed"])
                self.assertFalse(config["redesign_h7"]["action_changed"])
                self.assertFalse(config["redesign_h7"]["reward_changed"])
                self.assertFalse(config["redesign_h7"]["route_changed"])
                if behavior_state:
                    self.assertEqual(config["model"]["h7_residual_hidden"], 32)
                    self.assertTrue(config["redesign_h7"]["actor_only_behavior_path"])
                    self.assertFalse(config["redesign_h7"]["critic_behavior_path"])

    def test_frozen_job_matrices(self) -> None:
        smoke, _ = build_jobs(ROOT, "smoke")
        screen, _ = build_jobs(ROOT, "screen")
        confirm, _ = build_jobs(ROOT, "confirm")
        self.assertEqual(len(smoke), 2)
        self.assertEqual(len(screen), 6)
        self.assertEqual(len(confirm), 6)
        self.assertEqual({int(row["seed"]) for row in screen}, {131, 132, 133})
        self.assertEqual({int(row["seed"]) for row in confirm}, {141, 142, 143})
        self.assertEqual(
            {row["method"] for row in screen},
            {"Shared-PPO-LC", "Shared-DBH-LogitResidual-PPO"},
        )
        for rows in (smoke, screen, confirm):
            for field in ("run_name", "prefix", "output_dir", "log_path"):
                values = [row[field] for row in rows]
                self.assertEqual(len(values), len(set(values)))


if __name__ == "__main__":
    unittest.main()
