from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from agent.ppo import PPOActor, PPOCritic, _RolloutBuffer
from agent.shared_pressure_residual_ppo import (
    ControlOnlyPressurePPOCritic,
    PhasePressureResidualPPOActor,
    SharedPressureResidualPPOAgent,
)
from common.utils import load_config
from scripts.run_dbh_h10_jobs import build_jobs
from utils.traffic.phase_pressure import (
    PhasePressureProvider,
    build_phase_topology,
    normalize_phase_pressure,
)


ROOT = Path(__file__).resolve().parents[1]


class FakeIntersection:
    id = "I0"
    phases = (0, 1)
    phase_available_lanelinks = (
        (("in_a", "out_a"), ("in_b", "out_b")),
        (("in_c", "out_c"),),
    )


class FakeWorld:
    def __init__(self) -> None:
        self.counts = {
            "in_a": 8,
            "in_b": 3,
            "in_c": 2,
            "out_a": 1,
            "out_b": 2,
            "out_c": 5,
        }
        self.calls: list[str] = []

    def get_info(self, name: str):
        self.calls.append(name)
        return dict(self.counts)


class H10PressureProviderTest(unittest.TestCase):
    def test_topology_has_one_unique_entry_per_action(self) -> None:
        topology = build_phase_topology(FakeIntersection())
        self.assertEqual([item.action_index for item in topology], [0, 1])
        self.assertEqual(topology[0].incoming_lanes, ("in_a", "in_b"))
        self.assertEqual(topology[0].outgoing_lanes, ("out_a", "out_b"))

    def test_duplicate_raw_link_fails_closed(self) -> None:
        intersection = SimpleNamespace(
            id="bad",
            phases=(0,),
            phase_available_lanelinks=((('in', 'out'), ('in', 'out')),),
        )
        with self.assertRaisesRegex(ValueError, "duplicate lane links"):
            build_phase_topology(intersection)

    def test_normalization_is_finite_for_zero_equal_and_nonconstant_inputs(self) -> None:
        for raw in (
            np.array([0.0, 0.0]),
            np.array([3.0, 3.0]),
            np.array([7.0, -2.0]),
        ):
            normalized = normalize_phase_pressure(raw)
            self.assertTrue(np.isfinite(normalized).all())
            self.assertLessEqual(float(np.abs(normalized).max()), 1.0)
        np.testing.assert_array_equal(
            normalize_phase_pressure(np.array([0.0, 0.0])), np.zeros(2)
        )

    def test_provider_uses_only_lane_count_and_computes_action_pressure(self) -> None:
        world = FakeWorld()
        provider = PhasePressureProvider(world, FakeIntersection(), 100)
        pressure = provider.get_pressure()
        np.testing.assert_allclose(pressure, np.array([1.0, -3.0 / 8.0]))
        self.assertEqual(world.calls, ["lane_count"])
        self.assertEqual(provider.snapshot()["nonconstant_query_count"], 1)
        self.assertTrue(provider.snapshot()["read_only"])


class H10ActorCriticTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(41)
        state = torch.get_rng_state()
        self.baseline_actor = PPOActor(4, 2, 8, 8)
        self.baseline_critic = PPOCritic(4, 8, 8)
        torch.set_rng_state(state)
        self.actor = PhasePressureResidualPPOActor(4, 2, 2, 8, 8)
        self.critic = ControlOnlyPressurePPOCritic(4, 2, 8, 8)
        self.control = torch.randn(5, 4)
        self.pressure = torch.tensor(
            [[1.0, -0.5], [0.4, -0.2], [-0.8, 1.0], [0.2, 0.9], [0.0, 0.0]]
        )
        self.feature = torch.cat([self.control, self.pressure], dim=1)

    def test_zero_alpha_matches_h4_exactly(self) -> None:
        torch.testing.assert_close(
            self.actor(self.feature), self.baseline_actor(self.control), rtol=0, atol=0
        )
        torch.testing.assert_close(
            self.critic(self.feature), self.baseline_critic(self.control), rtol=0, atol=0
        )

    def test_nonconstant_pressure_has_nonzero_alpha_gradient(self) -> None:
        logits = self.actor(self.feature)
        loss = -torch.log_softmax(logits, dim=1)[:, 0].mean()
        loss.backward()
        self.assertIsNotNone(self.actor.alpha.grad)
        self.assertGreater(abs(float(self.actor.alpha.grad)), 0.0)

    def test_critic_is_pressure_independent(self) -> None:
        altered = torch.cat([self.control, self.pressure * 100.0], dim=1)
        torch.testing.assert_close(self.critic(self.feature), self.critic(altered))


class H10RolloutAlignmentTest(unittest.TestCase):
    def test_remember_uses_cached_action_time_pressure(self) -> None:
        agent = SharedPressureResidualPPOAgent.__new__(SharedPressureResidualPPOAgent)
        agent.phase = False
        agent.one_hot = True
        agent.pressure_dim = 2
        agent.reward_scale = 1.0
        agent.buffer = _RolloutBuffer(4)
        agent._cached_action_pressure = np.array([0.75, -0.25], dtype=np.float32)
        agent.remember(
            np.array([1.0, 2.0]),
            np.array([0]),
            np.array([1]),
            torch.tensor([[0.2, 0.8]]),
            np.array([-1.0]),
            np.array([9.0, 9.0]),
            np.array([1]),
            False,
            "key",
        )
        np.testing.assert_allclose(agent.buffer.s[0][-2:], [0.75, -0.25])
        np.testing.assert_allclose(agent.buffer.sp[0][-2:], [0.0, 0.0])
        self.assertIsNone(agent._cached_action_pressure)


class H10ConfigAndMatrixTest(unittest.TestCase):
    CONFIGS = {
        "smoke_redesign_h10_shared_ppo_lc": (1, False),
        "smoke_redesign_h10_shared_pressure_residual_ppo": (1, True),
        "exp_redesign_h10_shared_ppo_lc": (50, False),
        "exp_redesign_h10_shared_pressure_residual_ppo": (50, True),
        "confirm_redesign_h10_shared_ppo_lc": (200, False),
        "confirm_redesign_h10_shared_pressure_residual_ppo": (200, True),
    }

    def test_configs_preserve_frozen_boundaries(self) -> None:
        for config_name, (episodes, residual_enabled) in self.CONFIGS.items():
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
                h10 = config["redesign_h10"]
                self.assertEqual(h10["phase_pressure_residual"], residual_enabled)
                self.assertTrue(h10["parameter_sharing"])
                self.assertFalse(h10["behavior_input"])
                self.assertFalse(h10["critic_pressure_input"])
                self.assertFalse(h10["objective_changed"])
                self.assertFalse(h10["action_changed"])
                self.assertFalse(h10["reward_changed"])
                self.assertFalse(h10["route_changed"])
                if residual_enabled:
                    self.assertEqual(
                        config["model"]["h10_pressure_normalization"],
                        "per_intersection_max_abs_floor_1",
                    )

    def test_frozen_job_matrices(self) -> None:
        smoke, _ = build_jobs(ROOT, "smoke")
        screen, _ = build_jobs(ROOT, "screen")
        confirm, _ = build_jobs(ROOT, "confirm")
        self.assertEqual(len(smoke), 2)
        self.assertEqual(len(screen), 6)
        self.assertEqual(len(confirm), 6)
        self.assertEqual({int(row["seed"]) for row in screen}, {191, 192, 193})
        self.assertEqual({int(row["seed"]) for row in confirm}, {201, 202, 203})
        self.assertEqual(
            {row["method"] for row in screen},
            {"Shared-PPO-LC", "Shared-PressureResidual-PPO"},
        )
        for rows in (smoke, screen, confirm):
            for field in ("run_name", "prefix", "output_dir", "log_path"):
                values = [row[field] for row in rows]
                self.assertEqual(len(values), len(set(values)))


if __name__ == "__main__":
    unittest.main()
