from __future__ import annotations

import unittest
from pathlib import Path

import torch

from agent.ppo import PPOActor, PPOCritic
from agent.shared_centralized_critic_ppo import (
    CentralizedPPOCritic,
    synchronized_global_mean,
)
from common.utils import load_config
from scripts.run_dbh_h12_jobs import build_jobs


ROOT = Path(__file__).resolve().parents[1]


class H12SynchronizedContextTest(unittest.TestCase):
    def test_elementwise_mean_preserves_time_alignment(self) -> None:
        states = torch.tensor(
            [
                [[1.0, 2.0], [3.0, 4.0]],
                [[5.0, 6.0], [7.0, 8.0]],
            ]
        )
        torch.testing.assert_close(
            synchronized_global_mean(states),
            torch.tensor([[3.0, 4.0], [5.0, 6.0]]),
        )

    def test_invalid_or_nonfinite_context_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "\[N,T,D\]"):
            synchronized_global_mean(torch.zeros(2, 3))
        bad = torch.zeros(2, 3, 4)
        bad[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            synchronized_global_mean(bad)


class H12CriticTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(53)
        self.base = PPOCritic(4, 8, 8)
        self.critic = CentralizedPPOCritic(self.base, 4)
        self.local = torch.randn(7, 4)
        self.global_context = torch.randn(7, 4)
        self.feature = torch.cat([self.local, self.global_context], dim=1)

    def test_zero_global_columns_match_h4_exactly(self) -> None:
        torch.testing.assert_close(
            self.critic(self.feature), self.base(self.local), rtol=0, atol=0
        )
        self.assertEqual(float(self.critic.global_fc1.weight.abs().sum()), 0.0)

    def test_global_context_reaches_only_new_critic_columns(self) -> None:
        value = self.critic(self.feature)
        torch.mean((value - 1.0) ** 2).backward()
        self.assertIsNotNone(self.critic.global_fc1.weight.grad)
        self.assertGreater(
            float(self.critic.global_fc1.weight.grad.abs().sum()), 0.0
        )

    def test_actor_shape_remains_local_only(self) -> None:
        actor = PPOActor(4, 2, 8, 8)
        self.assertEqual(actor.fc1.in_features, 4)
        self.assertEqual(self.critic.fc1.in_features, 4)
        self.assertEqual(self.critic.global_fc1.in_features, 4)


class H12ConfigAndMatrixTest(unittest.TestCase):
    CONFIGS = {
        "smoke_redesign_h12_shared_ppo_lc": (1, False),
        "smoke_redesign_h12_shared_centralized_critic_ppo": (1, True),
        "exp_redesign_h12_shared_ppo_lc": (50, False),
        "exp_redesign_h12_shared_centralized_critic_ppo": (50, True),
        "confirm_redesign_h12_shared_ppo_lc": (200, False),
        "confirm_redesign_h12_shared_centralized_critic_ppo": (200, True),
    }

    def test_configs_preserve_frozen_boundaries(self) -> None:
        for name, (episodes, centralized) in self.CONFIGS.items():
            with self.subTest(config=name):
                config, _, duplicate_errors = load_config(
                    str(ROOT / "configs" / "tsc" / f"{name}.yml")
                )
                self.assertEqual(duplicate_errors, [])
                world = config["world"]
                self.assertTrue(world["only_signal_control"])
                self.assertTrue(world["disable_route_guidance"])
                self.assertTrue(world["disable_reroute"])
                self.assertTrue(world["disable_dynamic_assignment"])
                self.assertFalse(world["behavior_state"]["enabled"])
                self.assertFalse(world["behavior_reward"]["enabled"])
                self.assertEqual(config["trainer"]["episodes"], episodes)
                h12 = config["redesign_h12"]
                self.assertEqual(h12["centralized_critic"], centralized)
                self.assertFalse(h12["actor_global_context"])
                self.assertEqual(h12["critic_global_context"], centralized)
                self.assertFalse(h12["behavior_input"])
                self.assertTrue(h12["parameter_sharing"])
                for field in (
                    "objective_changed",
                    "action_changed",
                    "reward_changed",
                    "route_changed",
                ):
                    self.assertFalse(h12[field])
                if name.startswith("smoke_"):
                    self.assertEqual(config["model"]["update_interval"], 16)
                    self.assertEqual(h12["smoke_probe_update_interval"], 16)
                    self.assertTrue(h12["formal_update_interval_unchanged"])
                if centralized:
                    self.assertEqual(
                        h12["global_aggregation"],
                        "synchronized_elementwise_mean",
                    )
                    self.assertEqual(
                        float(h12["critic_global_columns_initialization"]), 0.0
                    )

    def test_frozen_job_matrices(self) -> None:
        smoke, _ = build_jobs(ROOT, "smoke")
        screen, _ = build_jobs(ROOT, "screen")
        confirm, _ = build_jobs(ROOT, "confirm")
        self.assertEqual(len(smoke), 2)
        self.assertEqual(len(screen), 6)
        self.assertEqual(len(confirm), 6)
        self.assertEqual({int(row["seed"]) for row in smoke}, {231})
        self.assertEqual({int(row["seed"]) for row in screen}, {231, 232, 233})
        self.assertEqual({int(row["seed"]) for row in confirm}, {241, 242, 243})
        self.assertEqual(
            {row["method"] for row in screen},
            {"Shared-PPO-LC", "Shared-CentralizedCritic-PPO"},
        )
        for rows in (smoke, screen, confirm):
            for field in ("run_name", "prefix", "output_dir", "log_path"):
                values = [row[field] for row in rows]
                self.assertEqual(len(values), len(set(values)))


if __name__ == "__main__":
    unittest.main()
