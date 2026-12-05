from __future__ import annotations

import pathlib
import unittest

import torch

from agent.ppo import PPOCritic
from agent.shared_local_critic_head_ppo import (
    LocalHeadPPOCritic,
    routed_critic_forward,
    unique_parameters,
)


class H16InitializationTests(unittest.TestCase):
    def test_initial_value_exactly_matches_h4(self) -> None:
        torch.manual_seed(1601)
        base = PPOCritic(5, hidden1=8, hidden2=8)
        state = torch.randn(7, 5)
        expected = base(state, train=False)
        candidate = LocalHeadPPOCritic(base)
        self.assertTrue(torch.equal(candidate(state, train=False), expected))
        self.assertEqual(candidate.head_parameter_delta_norm(), 0.0)

    def test_copying_head_preserves_global_rng(self) -> None:
        torch.manual_seed(1602)
        base = PPOCritic(5, hidden1=8, hidden2=8)
        before = torch.get_rng_state().clone()
        _ = LocalHeadPPOCritic(base)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))


class H16RoutingAndSharingTests(unittest.TestCase):
    def _critics(self):
        torch.manual_seed(1603)
        first = LocalHeadPPOCritic(PPOCritic(5, 8, 8))
        second = LocalHeadPPOCritic(PPOCritic(5, 8, 8))
        second.fc1 = first.fc1
        second.fc2 = first.fc2
        second.local_head.load_state_dict(first.local_head.state_dict())
        second.capture_initial_head()
        with torch.no_grad():
            first.local_head.weight.add_(0.02)
            second.local_head.weight.sub_(0.03)
        return first, second

    def test_unique_parameters_deduplicate_shared_trunk(self) -> None:
        first, second = self._critics()
        self.assertEqual(len(unique_parameters([first, second])), 8)
        self.assertIs(first.fc1, second.fc1)
        self.assertIs(first.fc2, second.fc2)
        self.assertIsNot(first.local_head, second.local_head)

    def test_routing_uses_correct_head(self) -> None:
        first, second = self._critics()
        states = torch.randn(6, 5)
        indices = torch.tensor([0, 1, 1, 0, 1, 0], dtype=torch.int64)
        actual = routed_critic_forward([first, second], states, indices, train=True)
        expected = torch.empty_like(actual)
        expected[indices == 0] = first(states[indices == 0], train=True)
        expected[indices == 1] = second(states[indices == 1], train=True)
        self.assertTrue(torch.allclose(actual, expected))

    def test_routing_backpropagates_to_all_heads(self) -> None:
        first, second = self._critics()
        states = torch.randn(6, 5)
        indices = torch.tensor([0, 1, 1, 0, 1, 0], dtype=torch.int64)
        routed_critic_forward([first, second], states, indices, train=True).square().mean().backward()
        self.assertGreater(float(first.local_head.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(second.local_head.weight.grad.abs().sum()), 0.0)

    def test_invalid_head_index_is_rejected(self) -> None:
        first, second = self._critics()
        with self.assertRaises(IndexError):
            routed_critic_forward(
                [first, second],
                torch.randn(2, 5),
                torch.tensor([0, 2], dtype=torch.int64),
                train=True,
            )


class H16BoundaryTests(unittest.TestCase):
    def test_source_has_no_route_future_reward_or_simulator_mutation_input(self) -> None:
        source = pathlib.Path("agent/shared_local_critic_head_ppo.py").read_text(
            encoding="utf-8"
        )
        for token in (
            "setRoute(",
            "rerouteTraveltime(",
            "changeTarget(",
            "vehicle.add(",
            "vehicle.remove(",
            "simulationStep(",
            "route_edges",
            "future_observation",
            "future_reward",
            "return_target",
            "behavior_provider",
        ):
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
