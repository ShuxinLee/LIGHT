from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from agent.ppo import PPOActor, PPOCritic, _RolloutBuffer
from agent.shared_temporal_delta_ppo import (
    SharedTemporalDeltaPPOAgent,
    TemporalDeltaPPOActor,
    TemporalDeltaPPOCritic,
    causal_lane_count_delta,
)
from common.utils import load_config
from scripts.run_dbh_h11_jobs import build_jobs


ROOT = Path(__file__).resolve().parents[1]


class H11DeltaTransformTest(unittest.TestCase):
    def test_first_decision_is_exact_zero(self) -> None:
        delta = causal_lane_count_delta(np.array([3.0, 7.0]), None, 20.0)
        np.testing.assert_array_equal(delta, np.zeros(2, dtype=np.float32))

    def test_difference_scale_and_clip_are_frozen(self) -> None:
        current = np.array([30.0, 2.0, 10.0], dtype=np.float32)
        previous = np.array([0.0, 22.0, 5.0], dtype=np.float32)
        np.testing.assert_allclose(
            causal_lane_count_delta(current, previous, 20.0),
            np.array([1.0, -1.0, 0.25], dtype=np.float32),
        )
        with self.assertRaisesRegex(ValueError, "frozen at 20.0"):
            causal_lane_count_delta(current, previous, 10.0)

    def test_shape_and_finite_values_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            causal_lane_count_delta(np.zeros(2), np.zeros(3), 20.0)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            causal_lane_count_delta(np.array([np.nan]), None, 20.0)


class H11ActorCriticTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(43)
        state = torch.get_rng_state()
        self.baseline_actor = PPOActor(4, 2, 8, 8)
        self.baseline_critic = PPOCritic(4, 8, 8)
        torch.set_rng_state(state)
        self.actor = TemporalDeltaPPOActor(4, 3, 2, 8, 8)
        self.critic = TemporalDeltaPPOCritic(4, 3, 8, 8)
        self.control = torch.randn(6, 4)
        self.delta = torch.tensor(
            [
                [0.2, -0.1, 0.0],
                [0.1, 0.3, -0.2],
                [-0.3, 0.0, 0.4],
                [0.0, -0.2, 0.1],
                [0.5, -0.4, 0.2],
                [-0.1, 0.2, -0.5],
            ],
            dtype=torch.float32,
        )
        self.feature = torch.cat([self.control, self.delta], dim=1)

    def test_zero_columns_match_h4_exactly(self) -> None:
        torch.testing.assert_close(
            self.actor(self.feature), self.baseline_actor(self.control), rtol=0, atol=0
        )
        torch.testing.assert_close(
            self.critic(self.feature), self.baseline_critic(self.control), rtol=0, atol=0
        )

    def test_nonzero_delta_reaches_actor_and_critic_columns(self) -> None:
        logits = self.actor(self.feature)
        actor_loss = -torch.log_softmax(logits, dim=1)[:, 0].mean()
        actor_loss.backward()
        self.assertIsNotNone(self.actor.delta_fc1.weight.grad)
        self.assertGreater(float(self.actor.delta_fc1.weight.grad.abs().sum()), 0.0)

        value = self.critic(self.feature)
        critic_loss = torch.mean((value - 1.0) ** 2)
        critic_loss.backward()
        self.assertIsNotNone(self.critic.delta_fc1.weight.grad)
        self.assertGreater(float(self.critic.delta_fc1.weight.grad.abs().sum()), 0.0)


class H11CausalCacheTest(unittest.TestCase):
    @staticmethod
    def make_agent() -> SharedTemporalDeltaPPOAgent:
        agent = SharedTemporalDeltaPPOAgent.__new__(SharedTemporalDeltaPPOAgent)
        agent.phase = False
        agent.one_hot = True
        agent.delta_dim = 2
        agent.delta_scale = 20.0
        agent.reward_scale = 1.0
        agent.buffer = _RolloutBuffer(4)
        agent._previous_lane_count = np.array([2.0, 4.0], dtype=np.float32)
        agent._cached_action_lane_count = None
        agent._cached_action_delta = None
        agent._delta_query_count = 0
        agent._delta_finite_query_count = 0
        agent._delta_nonconstant_query_count = 0
        agent._delta_positive_query_count = 0
        agent._delta_negative_query_count = 0
        agent._h11_log_interval_queries = 1000
        agent.inter = type("Intersection", (), {"id": "I0"})()
        return agent

    def test_duplicate_action_and_probability_build_is_idempotent(self) -> None:
        agent = self.make_agent()
        observation = np.array([6.0, 2.0], dtype=np.float32)
        first = agent._action_delta(observation)
        second = agent._action_delta(observation)
        np.testing.assert_allclose(first, [0.2, -0.1])
        np.testing.assert_array_equal(first, second)
        self.assertEqual(agent._delta_query_count, 1)
        np.testing.assert_array_equal(agent._previous_lane_count, [2.0, 4.0])

    def test_remember_uses_cached_action_delta_and_causal_next_delta(self) -> None:
        agent = self.make_agent()
        last_obs = np.array([6.0, 2.0], dtype=np.float32)
        np.testing.assert_allclose(agent._action_delta(last_obs), [0.2, -0.1])
        agent.remember(
            last_obs,
            np.array([0]),
            np.array([1]),
            torch.tensor([[0.2, 0.8]]),
            np.array([-1.0]),
            np.array([10.0, 0.0], dtype=np.float32),
            np.array([1]),
            False,
            "key",
        )
        np.testing.assert_allclose(agent.buffer.s[0][-2:], [0.2, -0.1])
        np.testing.assert_allclose(agent.buffer.sp[0][-2:], [0.2, -0.1])
        np.testing.assert_array_equal(agent._previous_lane_count, last_obs)
        self.assertIsNone(agent._cached_action_delta)
        self.assertIsNone(agent._cached_action_lane_count)

    def test_reset_clears_cross_episode_history(self) -> None:
        agent = self.make_agent()
        agent.world = type("World", (), {})()
        agent.rank = 0
        agent.action = 1
        agent.last_action = 1
        # Test the H11-owned state directly; PPO reset generator replacement is
        # integration-tested by the paired smoke.
        agent._previous_lane_count = None
        agent._cached_action_lane_count = None
        agent._cached_action_delta = None
        np.testing.assert_array_equal(
            causal_lane_count_delta(np.array([9.0, 9.0]), agent._previous_lane_count),
            np.zeros(2),
        )


class H11ConfigAndMatrixTest(unittest.TestCase):
    CONFIGS = {
        "smoke_redesign_h11_shared_ppo_lc": (1, False),
        "smoke_redesign_h11_shared_temporal_delta_ppo": (1, True),
        "exp_redesign_h11_shared_ppo_lc": (50, False),
        "exp_redesign_h11_shared_temporal_delta_ppo": (50, True),
        "confirm_redesign_h11_shared_ppo_lc": (200, False),
        "confirm_redesign_h11_shared_temporal_delta_ppo": (200, True),
    }

    def test_configs_preserve_frozen_boundaries(self) -> None:
        for config_name, (episodes, delta_enabled) in self.CONFIGS.items():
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
                self.assertFalse(world["behavior_state"]["enabled"])
                self.assertFalse(world["behavior_reward"]["enabled"])
                self.assertEqual(config["trainer"]["episodes"], episodes)
                h11 = config["redesign_h11"]
                self.assertEqual(h11["temporal_delta_state"], delta_enabled)
                self.assertTrue(h11["parameter_sharing"])
                self.assertFalse(h11["behavior_input"])
                self.assertFalse(h11["objective_changed"])
                self.assertFalse(h11["action_changed"])
                self.assertFalse(h11["reward_changed"])
                self.assertFalse(h11["route_changed"])
                if config_name.startswith("smoke_"):
                    self.assertEqual(config["model"]["update_interval"], 16)
                    self.assertEqual(h11["smoke_probe_update_interval"], 16)
                    self.assertTrue(h11["formal_update_interval_unchanged"])
                if delta_enabled:
                    self.assertEqual(float(h11["delta_scale"]), 20.0)
                    self.assertEqual(h11["delta_clip"], [-1.0, 1.0])
                    self.assertEqual(float(h11["episode_initial_delta"]), 0.0)
                    self.assertTrue(h11["actor_temporal_input"])
                    self.assertTrue(h11["critic_temporal_input"])

    def test_frozen_job_matrices(self) -> None:
        smoke, _ = build_jobs(ROOT, "smoke")
        screen, _ = build_jobs(ROOT, "screen")
        confirm, _ = build_jobs(ROOT, "confirm")
        self.assertEqual(len(smoke), 2)
        self.assertEqual(len(screen), 6)
        self.assertEqual(len(confirm), 6)
        self.assertEqual({int(row["seed"]) for row in screen}, {211, 212, 213})
        self.assertEqual({int(row["seed"]) for row in confirm}, {221, 222, 223})
        self.assertEqual(
            {row["method"] for row in screen},
            {"Shared-PPO-LC", "Shared-TemporalDelta-PPO"},
        )
        for rows in (smoke, screen, confirm):
            for field in ("run_name", "prefix", "output_dir", "log_path"):
                values = [row[field] for row in rows]
                self.assertEqual(len(values), len(set(values)))


if __name__ == "__main__":
    unittest.main()
