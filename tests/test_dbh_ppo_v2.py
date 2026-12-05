import math
import unittest

import numpy as np
import torch

from agent.dbh_ppo_v2 import (
    BEHAVIOR_DIM,
    ExpertsPPOActor,
    FiLMPPOActor,
    LaneCountFiLMPPOActor,
    compose_advanced_traffic_state,
    reliability_aware_behavior_context,
)
from agent.ppo import PPOActor


class ReliabilityAwareBehaviorContextTest(unittest.TestCase):
    def test_observed_balanced_behavior_is_not_fallback(self) -> None:
        context = reliability_aware_behavior_context(
            {
                "calm_share": 1.0 / 3.0,
                "neutral_share": 1.0 / 3.0,
                "aggressive_share": 1.0 / 3.0,
                "behavior_entropy": math.log(3.0),
                "trip_count": 20,
                "is_default": False,
            }
        )
        self.assertEqual(context.shape, (BEHAVIOR_DIM,))
        self.assertAlmostEqual(float(context[3]), 1.0, places=6)
        self.assertAlmostEqual(float(context[4]), 1.0, places=6)
        self.assertAlmostEqual(float(context[5]), 1.0, places=6)

    def test_uniform_missing_fallback_has_zero_reliability(self) -> None:
        context = reliability_aware_behavior_context(
            {
                "calm_share": 1.0 / 3.0,
                "neutral_share": 1.0 / 3.0,
                "aggressive_share": 1.0 / 3.0,
                "behavior_entropy": math.log(3.0),
                "trip_count": 0,
                "is_default": True,
            }
        )
        self.assertAlmostEqual(float(context[3]), 1.0, places=6)
        self.assertAlmostEqual(float(context[4]), 0.0, places=6)
        self.assertAlmostEqual(float(context[5]), 0.0, places=6)

    def test_shares_are_clipped_and_normalized(self) -> None:
        context = reliability_aware_behavior_context(
            {
                "calm_share": -1.0,
                "neutral_share": 1.0,
                "aggressive_share": 3.0,
                "behavior_entropy": 0.0,
                "trip_count": 4,
                "is_default": False,
            }
        )
        np.testing.assert_allclose(context[:3], [0.0, 0.25, 0.75], atol=1e-6)


class AdvancedTrafficStateTest(unittest.TestCase):
    def test_state_contains_counts_waiting_ratios_and_phase_duration(self) -> None:
        state = compose_advanced_traffic_state(
            lane_counts=np.asarray([10.0, 4.0]),
            lane_waiting_counts=np.asarray([5.0, 4.0]),
            phase_duration=30.0,
            count_scale=20.0,
            waiting_scale=10.0,
            phase_duration_scale=60.0,
        )
        np.testing.assert_allclose(
            state,
            [0.5, 0.2, 0.5, 0.4, 0.5, 1.0, 0.5],
            atol=1e-6,
        )

    def test_mismatched_lane_shapes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compose_advanced_traffic_state(np.zeros(2), np.zeros(3), 0.0)


class BehaviorConditioningInitializationTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.control_dim = 9
        self.action_dim = 4
        self.control = torch.randn(2, self.control_dim)
        self.behavior_a = torch.tensor(
            [[0.7, 0.2, 0.1, 0.73, 1.0, 1.0], [0.7, 0.2, 0.1, 0.73, 1.0, 1.0]],
            dtype=torch.float32,
        )
        self.behavior_b = torch.tensor(
            [[0.1, 0.2, 0.7, 0.73, 1.0, 1.0], [0.1, 0.2, 0.7, 0.73, 1.0, 1.0]],
            dtype=torch.float32,
        )

    def test_film_starts_from_behavior_neutral_policy(self) -> None:
        actor = FiLMPPOActor(self.control_dim, BEHAVIOR_DIM, self.action_dim, 32, 0.25)
        logits_a = actor(torch.cat([self.control, self.behavior_a], dim=-1))
        logits_b = actor(torch.cat([self.control, self.behavior_b], dim=-1))
        torch.testing.assert_close(logits_a, logits_b)

    def test_experts_start_from_behavior_neutral_policy(self) -> None:
        actor = ExpertsPPOActor(self.control_dim, BEHAVIOR_DIM, self.action_dim, 32, 0.5)
        logits_a = actor(torch.cat([self.control, self.behavior_a], dim=-1))
        logits_b = actor(torch.cat([self.control, self.behavior_b], dim=-1))
        torch.testing.assert_close(logits_a, logits_b)

    def test_film_and_expert_parameters_receive_gradients(self) -> None:
        film = FiLMPPOActor(self.control_dim, BEHAVIOR_DIM, self.action_dim, 32, 0.25)
        experts = ExpertsPPOActor(self.control_dim, BEHAVIOR_DIM, self.action_dim, 32, 0.5)
        feature = torch.cat([self.control, self.behavior_a], dim=-1)
        film(feature).sum().backward()
        experts(feature).sum().backward()
        self.assertGreater(float(film.backbone.film.weight.grad.abs().sum()), 0.0)
        expert_gradient = sum(
            float(layer.weight.grad.abs().sum()) for layer in experts.head.experts
        )
        self.assertGreater(expert_gradient, 0.0)


class FrozenLaneCountFiLMInitializationTest(unittest.TestCase):
    def test_control_path_matches_original_ppo_at_initialization(self) -> None:
        torch.manual_seed(29)
        baseline = PPOActor(9, 4, 32, 24)
        candidate = LaneCountFiLMPPOActor(9, BEHAVIOR_DIM, 4, 32, 24, 0.25)
        for name in ("fc1", "fc2", "out"):
            getattr(candidate, name).load_state_dict(getattr(baseline, name).state_dict())
        control = torch.randn(3, 9)
        behavior_a = torch.tensor([[0.7, 0.2, 0.1, 0.7, 1.0, 1.0]] * 3)
        behavior_b = torch.tensor([[0.1, 0.2, 0.7, 0.7, 1.0, 1.0]] * 3)
        expected = baseline(control)
        torch.testing.assert_close(candidate(torch.cat([control, behavior_a], dim=-1)), expected)
        torch.testing.assert_close(candidate(torch.cat([control, behavior_b], dim=-1)), expected)

    def test_film_parameters_receive_gradients(self) -> None:
        candidate = LaneCountFiLMPPOActor(9, BEHAVIOR_DIM, 4, 32, 24, 0.25)
        control = torch.randn(3, 9)
        behavior = torch.tensor([[0.7, 0.2, 0.1, 0.7, 1.0, 1.0]] * 3)
        candidate(torch.cat([control, behavior], dim=-1)).sum().backward()
        self.assertGreater(float(candidate.film.weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
