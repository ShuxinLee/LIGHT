from __future__ import annotations

import unittest

import torch

from agent.ppo import PPOActor, PPOCritic
from agent.shared_phase_behavior_residual_ppo import (
    ControlOnlyPhaseBehaviorPPOCritic,
    PhaseBehaviorResidualPPOActor,
)


class B24PhaseBehaviorResidualTests(unittest.TestCase):
    def test_zero_initialized_actor_matches_ppo(self) -> None:
        torch.manual_seed(24)
        base = PPOActor(14, 4, 32, 32)
        candidate = PhaseBehaviorResidualPPOActor(14, 4, 32, 32, 16, 4)
        candidate.fc1.load_state_dict(base.fc1.state_dict())
        candidate.fc2.load_state_dict(base.fc2.state_dict())
        candidate.out.load_state_dict(base.out.state_dict())
        control = torch.randn(7, 14)
        behavior = torch.randn(7, 16)
        self.assertTrue(torch.equal(base(control), candidate(torch.cat([control, behavior], dim=1))))

    def test_critic_ignores_behavior_features(self) -> None:
        torch.manual_seed(25)
        base = PPOCritic(14, 32, 32)
        candidate = ControlOnlyPhaseBehaviorPPOCritic(14, 4, 32, 32, 4)
        candidate.load_state_dict(base.state_dict())
        control = torch.randn(5, 14)
        behavior_a = torch.randn(5, 16)
        behavior_b = torch.randn(5, 16)
        value_a = candidate(torch.cat([control, behavior_a], dim=1))
        value_b = candidate(torch.cat([control, behavior_b], dim=1))
        self.assertTrue(torch.equal(value_a, value_b))
        self.assertTrue(torch.equal(base(control), value_a))

    def test_residual_head_receives_gradient(self) -> None:
        actor = PhaseBehaviorResidualPPOActor(14, 4, 32, 32, 16, 4)
        feature = torch.randn(8, 30)
        actor(feature).sum().backward()
        self.assertIsNotNone(actor.phase_out.weight.grad)
        self.assertGreater(float(actor.phase_out.weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
