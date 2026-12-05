from __future__ import annotations

import pathlib
import unittest

import numpy as np
import torch

from agent.ppo import PPOActor, PPOCritic
from agent.shared_local_neighbor_ppo import (
    LocalNeighborPPOActor,
    LocalNeighborPPOCritic,
    degree_normalized_neighbor_mean,
    validate_neighbor_adjacency,
)
from trainer.tsc_trainer import TSCTrainer


class H13NeighborAggregationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.adjacency_np = np.asarray(
            [
                [0, 1, 0],
                [1, 0, 1],
                [0, 1, 0],
            ],
            dtype=np.float32,
        )
        self.adjacency = torch.tensor(self.adjacency_np)

    def test_validate_neighbor_adjacency(self) -> None:
        actual = validate_neighbor_adjacency(self.adjacency_np)
        np.testing.assert_array_equal(actual, self.adjacency_np)

    def test_rejects_asymmetric_or_isolated_adjacency(self) -> None:
        with self.assertRaises(ValueError):
            validate_neighbor_adjacency(np.asarray([[0, 1], [0, 0]], np.float32))
        with self.assertRaises(ValueError):
            validate_neighbor_adjacency(np.zeros((3, 3), np.float32))

    def test_degree_normalized_neighbor_mean_2d(self) -> None:
        states = torch.tensor([[1.0], [3.0], [9.0]])
        actual = degree_normalized_neighbor_mean(states, self.adjacency)
        expected = torch.tensor([[3.0], [5.0], [3.0]])
        self.assertTrue(torch.allclose(actual, expected))

    def test_degree_normalized_neighbor_mean_3d_keeps_time_alignment(self) -> None:
        states = torch.tensor(
            [
                [[1.0], [2.0]],
                [[3.0], [4.0]],
                [[9.0], [10.0]],
            ]
        )
        actual = degree_normalized_neighbor_mean(states, self.adjacency)
        expected = torch.tensor(
            [
                [[3.0], [4.0]],
                [[5.0], [6.0]],
                [[3.0], [4.0]],
            ]
        )
        self.assertTrue(torch.allclose(actual, expected))


class H13ZeroInitializationTests(unittest.TestCase):
    def test_actor_initial_output_matches_h4_actor(self) -> None:
        torch.manual_seed(13)
        base = PPOActor(4, 3, hidden1=8, hidden2=8)
        local = torch.randn(5, 4)
        neighbor = torch.randn(5, 4)
        expected = base(local, train=False)
        candidate = LocalNeighborPPOActor(base, neighbor_dim=4)
        actual = candidate(torch.cat([local, neighbor], dim=1), train=False)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(
            float(candidate.neighbor_fc1.weight.norm().detach()), 0.0
        )

    def test_critic_initial_output_matches_h4_critic(self) -> None:
        torch.manual_seed(14)
        base = PPOCritic(4, hidden1=8, hidden2=8)
        local = torch.randn(5, 4)
        neighbor = torch.randn(5, 4)
        expected = base(local, train=False)
        candidate = LocalNeighborPPOCritic(base, neighbor_dim=4)
        actual = candidate(torch.cat([local, neighbor], dim=1), train=False)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(
            float(candidate.neighbor_fc1.weight.norm().detach()), 0.0
        )

    def test_nonzero_neighbor_columns_can_change_actor_output(self) -> None:
        torch.manual_seed(15)
        base = PPOActor(4, 3, hidden1=8, hidden2=8)
        candidate = LocalNeighborPPOActor(base, neighbor_dim=4)
        local = torch.randn(5, 4)
        neighbor = torch.ones(5, 4)
        baseline = candidate(torch.cat([local, neighbor], dim=1), train=False)
        with torch.no_grad():
            candidate.neighbor_fc1.weight.fill_(0.05)
        changed = candidate(torch.cat([local, neighbor], dim=1), train=False)
        self.assertGreater(float((changed - baseline).abs().max()), 0.0)


class H13TrainerHookTests(unittest.TestCase):
    def test_optional_joint_context_hook_is_candidate_only(self) -> None:
        calls = []

        class Candidate:
            def prepare_joint_context(self, observations, phases, test=False):
                calls.append((observations, phases, test))

        trainer = TSCTrainer.__new__(TSCTrainer)
        trainer.agents = [Candidate()]
        trainer._prepare_joint_action_context([1], [2], test=True)
        self.assertEqual(calls, [([1], [2], True)])

        trainer.agents = [object()]
        trainer._prepare_joint_action_context([1], [2], test=False)
        self.assertEqual(len(calls), 1)

    def test_source_has_no_route_or_simulator_mutation(self) -> None:
        source = pathlib.Path("agent/shared_local_neighbor_ppo.py").read_text(
            encoding="utf-8"
        )
        for token in (
            "setRoute(",
            "rerouteTraveltime(",
            "changeTarget(",
            "vehicle.add(",
            "vehicle.remove(",
            "simulationStep(",
        ):
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
