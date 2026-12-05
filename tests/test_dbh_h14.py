from __future__ import annotations

import pathlib
import unittest

import torch

from agent.ppo import PPOActor, PPOCritic
from agent.shared_recurrent_ppo import (
    RecurrentResidualPPOActor,
    RecurrentResidualPPOCritic,
    contiguous_sequence_slices,
)


class H14SequencePartitionTests(unittest.TestCase):
    def test_chunks_cover_all_transitions_without_crossing_episode(self) -> None:
        episode_ids = [1] * 19 + [2] * 7 + [3] * 33
        slices = contiguous_sequence_slices(episode_ids, 16)
        covered = []
        for start, end in slices:
            self.assertLessEqual(end - start, 16)
            self.assertEqual(len(set(episode_ids[start:end])), 1)
            covered.extend(range(start, end))
        self.assertEqual(covered, list(range(len(episode_ids))))

    def test_rejects_nonpositive_sequence_length(self) -> None:
        with self.assertRaises(ValueError):
            contiguous_sequence_slices([1, 1], 0)


class H14ZeroInitializationTests(unittest.TestCase):
    def test_actor_initial_output_exactly_matches_h4(self) -> None:
        torch.manual_seed(1401)
        base = PPOActor(5, 3, hidden1=8, hidden2=8)
        feature = torch.randn(4, 5)
        expected = base(feature, train=False)
        candidate = RecurrentResidualPPOActor(base, hidden_width=32)
        hidden = torch.randn(1, 4, 32)
        actual, _ = candidate.step(feature, hidden, train=False)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(float(candidate.recurrent_residual.weight.norm()), 0.0)

    def test_critic_initial_output_exactly_matches_h4(self) -> None:
        torch.manual_seed(1402)
        base = PPOCritic(5, hidden1=8, hidden2=8)
        feature = torch.randn(4, 5)
        expected = base(feature, train=False)
        candidate = RecurrentResidualPPOCritic(base, input_dim=5, hidden_width=32)
        hidden = torch.randn(1, 4, 32)
        actual, _ = candidate.step(feature, hidden, train=False)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(float(candidate.recurrent_residual.weight.norm()), 0.0)

    def test_recurrent_path_receives_gradients_after_residual_opens(self) -> None:
        torch.manual_seed(1403)
        actor = RecurrentResidualPPOActor(
            PPOActor(5, 3, hidden1=8, hidden2=8), hidden_width=32
        )
        with torch.no_grad():
            actor.recurrent_residual.weight.fill_(0.02)
        feature = torch.randn(2, 6, 5)
        hidden = torch.zeros(1, 2, 32)
        logits, _ = actor.sequence(feature, hidden, train=True)
        logits.square().mean().backward()
        self.assertGreater(float(actor.recurrent_residual.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(actor.memory.weight_ih_l0.grad.abs().sum()), 0.0)


class H14BoundaryTests(unittest.TestCase):
    def test_source_has_no_route_future_reward_or_simulator_mutation_input(self) -> None:
        source = pathlib.Path("agent/shared_recurrent_ppo.py").read_text(encoding="utf-8")
        for token in (
            "setRoute(", "rerouteTraveltime(", "changeTarget(", "vehicle.add(",
            "vehicle.remove(", "simulationStep(", "route_edges", "future_observation",
        ):
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
