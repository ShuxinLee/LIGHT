from __future__ import annotations

import pathlib
import unittest

import torch

from agent.ppo import PPOActor, PPOCritic
from agent.shared_local_adapter_ppo import (
    LocalAdapterPPOActor,
    LocalAdapterPPOCritic,
    routed_forward,
    unique_parameters,
)


class H15ZeroInitializationTests(unittest.TestCase):
    def test_actor_initial_output_exactly_matches_h4(self) -> None:
        torch.manual_seed(1501)
        base = PPOActor(5, 3, hidden1=8, hidden2=8)
        feature = torch.randn(7, 5)
        expected = base(feature, train=False)
        with torch.random.fork_rng(devices=[]):
            candidate = LocalAdapterPPOActor(base, rank=4)
        actual = candidate(feature, train=False)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(float(candidate.local_adapter.up.weight.norm()), 0.0)

    def test_critic_initial_output_exactly_matches_h4(self) -> None:
        torch.manual_seed(1502)
        base = PPOCritic(5, hidden1=8, hidden2=8)
        feature = torch.randn(7, 5)
        expected = base(feature, train=False)
        with torch.random.fork_rng(devices=[]):
            candidate = LocalAdapterPPOCritic(base, rank=4)
        actual = candidate(feature, train=False)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(float(candidate.local_adapter.up.weight.norm()), 0.0)

    def test_adapter_initialization_can_preserve_global_rng(self) -> None:
        torch.manual_seed(1503)
        base = PPOActor(5, 3, hidden1=8, hidden2=8)
        state_before = torch.get_rng_state().clone()
        with torch.random.fork_rng(devices=[]):
            _ = LocalAdapterPPOActor(base, rank=4)
        self.assertTrue(torch.equal(torch.get_rng_state(), state_before))


class H15RoutingAndSharingTests(unittest.TestCase):
    def _actors(self):
        torch.manual_seed(1504)
        first = LocalAdapterPPOActor(PPOActor(5, 3, 8, 8), rank=4)
        second = LocalAdapterPPOActor(PPOActor(5, 3, 8, 8), rank=4)
        second.fc1 = first.fc1
        second.fc2 = first.fc2
        second.out = first.out
        with torch.no_grad():
            first.local_adapter.up.weight.fill_(0.02)
            second.local_adapter.up.weight.fill_(-0.03)
        return first, second

    def test_unique_parameters_deduplicate_shared_trunk(self) -> None:
        first, second = self._actors()
        parameters = unique_parameters([first, second])
        self.assertEqual(len(parameters), 10)
        self.assertIs(first.fc1, second.fc1)
        self.assertIsNot(first.local_adapter, second.local_adapter)

    def test_routed_forward_uses_correct_local_adapter(self) -> None:
        first, second = self._actors()
        states = torch.randn(6, 5)
        indices = torch.tensor([0, 1, 1, 0, 1, 0], dtype=torch.int64)
        actual = routed_forward([first, second], states, indices, 3, train=True)
        expected = torch.empty_like(actual)
        expected[indices == 0] = first(states[indices == 0], train=True)
        expected[indices == 1] = second(states[indices == 1], train=True)
        self.assertTrue(torch.allclose(actual, expected))

    def test_routed_forward_backpropagates_to_both_adapters(self) -> None:
        first, second = self._actors()
        states = torch.randn(6, 5)
        indices = torch.tensor([0, 1, 1, 0, 1, 0], dtype=torch.int64)
        routed_forward([first, second], states, indices, 3, train=True).square().mean().backward()
        self.assertGreater(float(first.local_adapter.up.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(second.local_adapter.up.weight.grad.abs().sum()), 0.0)

    def test_invalid_adapter_index_is_rejected(self) -> None:
        first, second = self._actors()
        with self.assertRaises(IndexError):
            routed_forward(
                [first, second], torch.randn(2, 5),
                torch.tensor([0, 2], dtype=torch.int64), 3, train=True,
            )


class H15BoundaryTests(unittest.TestCase):
    def test_source_has_no_route_future_reward_or_simulator_mutation_input(self) -> None:
        source = pathlib.Path("agent/shared_local_adapter_ppo.py").read_text(encoding="utf-8")
        for token in (
            "setRoute(", "rerouteTraveltime(", "changeTarget(", "vehicle.add(",
            "vehicle.remove(", "simulationStep(", "route_edges", "future_observation",
            "future_reward", "return_target", "behavior_provider",
        ):
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
