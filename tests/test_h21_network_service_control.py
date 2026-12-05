"""Synthetic engineering contracts, not evidence of traffic control gains."""
import unittest
import torch
from utils.behavior.network_service_control import (
    MovementServiceModel, constrained_flow, joint_sequence_search,
)


class NetworkServiceTests(unittest.TestCase):
    def test_model_update(self) -> None:
        torch.manual_seed(901)
        model = MovementServiceModel(4)
        x = torch.randn(2, 3, 5, 4)
        before = model.head.weight.detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        for _ in range(5):
            optimizer.zero_grad()
            prediction = model(x)
            self.assertTrue(bool((prediction >= 0).all()))
            (prediction - 2).square().mean().backward()
            optimizer.step()
        self.assertFalse(torch.equal(before, model.head.weight))

    def test_conservation_and_competing_storage(self) -> None:
        torch.manual_seed(902)
        count = torch.tensor([[8., 7., 9.]])
        capacity = torch.tensor([[10., 10., 10.]])
        request = torch.tensor([[8., 7., 6.]], requires_grad=True)
        updated, flow, exported = constrained_flow(
            count, capacity, request, torch.tensor([0, 1, 0]), torch.tensor([2, 2, -1]))
        self.assertTrue(bool((updated >= 0).all() and (updated <= capacity).all()))
        self.assertAlmostEqual(float(flow[0, :2].sum()), 1., places=5)
        torch.testing.assert_close(updated.sum(1) + exported, count.sum(1))
        flow.sum().backward()
        self.assertTrue(bool(torch.isfinite(request.grad).all()))

    def test_red_and_blocked(self) -> None:
        count = torch.tensor([[5., 10.]])
        updated, flow, _ = constrained_flow(count, torch.tensor([[10., 10.]]),
            torch.tensor([[4., 0.]]), torch.tensor([0, 1]), torch.tensor([1, -1]))
        torch.testing.assert_close(updated, count)
        self.assertEqual(float(flow.sum()), 0.)

    def test_joint_neighbor_cost(self) -> None:
        initial = torch.zeros((3, 2), dtype=torch.long)
        def score(plan: torch.Tensor) -> float:
            return float((plan[:, 0] == plan[:, 1]).sum())
        plan, value = joint_sequence_search(initial, 4, score)
        self.assertLess(value, score(initial))
        self.assertEqual(int(initial.sum()), 0)
        self.assertEqual(tuple(plan.shape), (3, 2))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            MovementServiceModel(4)(torch.full((1, 1, 2, 4), float('nan')))
        with self.assertRaises(ValueError):
            joint_sequence_search(torch.zeros((1, 2), dtype=torch.long), 4, lambda _: float('nan'))
        with self.assertRaises(ValueError):
            constrained_flow(torch.tensor([[2.]]), torch.tensor([[1.]]),
                torch.tensor([[1.]]), torch.tensor([0]), torch.tensor([-1]))


if __name__ == '__main__':
    unittest.main()
