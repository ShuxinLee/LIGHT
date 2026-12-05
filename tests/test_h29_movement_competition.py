"""Synthetic architecture fixtures, never traffic performance evidence."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from utils.traffic.movement_competition_q import (
    MovementCompetitionQ,
    build_movement_layout,
)


class LayoutTests(unittest.TestCase):
    def fixture(self) -> SimpleNamespace:
        return SimpleNamespace(
            id="fixture-junction", phases=[0, 1, 2, 3],
            phase_available_lanelinks=[
                [("north", "south"), ("south", "north")],
                [("east", "west"), ("west", "east")],
                [("north", "east")], [("south", "west")],
            ],
        )

    def test_four_existing_actions_are_preserved(self) -> None:
        inter = self.fixture()
        layout = build_movement_layout(inter)
        self.assertEqual(layout.phase_movement_mask.shape, (4, 6))
        for action, row in enumerate(layout.phase_movement_mask):
            mapped = {layout.movements[j] for j in np.flatnonzero(row)}
            self.assertEqual(mapped, set(inter.phase_available_lanelinks[action]))

    def test_no_mutation_and_readonly_mask(self) -> None:
        inter = self.fixture()
        original = [list(links) for links in inter.phase_available_lanelinks]
        layout = build_movement_layout(inter)
        self.assertEqual(original, inter.phase_available_lanelinks)
        with self.assertRaises(ValueError):
            layout.phase_movement_mask[0, 0] = False

    def test_rejects_wrong_action_map(self) -> None:
        inter = self.fixture()
        inter.phases = list(range(8))
        with self.assertRaises(ValueError):
            build_movement_layout(inter)

    def test_rejects_duplicate_movement_in_one_phase(self) -> None:
        inter = self.fixture()
        inter.phase_available_lanelinks[0].append(("north", "south"))
        with self.assertRaises(ValueError):
            build_movement_layout(inter)


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(29)
        self.traffic = torch.randn(16, 6, 10)
        self.behavior = torch.randn(16, 6, 15)
        mask = build_movement_layout(LayoutTests().fixture()).phase_movement_mask
        self.mask = torch.as_tensor(mask.copy()).unsqueeze(0).repeat(16, 1, 1)
        self.neutral = MovementCompetitionQ(use_behavior=False)
        self.behavior_model = MovementCompetitionQ(use_behavior=True)
        self.behavior_model.load_state_dict(self.neutral.state_dict())

    def test_all_sixteen_nodes_four_phase_values(self) -> None:
        scores = self.neutral(self.traffic, self.mask)
        self.assertEqual(tuple(scores.shape), (16, 4))
        self.assertTrue(torch.isfinite(scores).all())

    def test_equal_initial_values_and_parameter_budget(self) -> None:
        first = self.neutral(self.traffic, self.mask)
        second = self.behavior_model(self.traffic, self.mask, self.behavior)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertEqual(
            sum(p.numel() for p in self.neutral.parameters()),
            sum(p.numel() for p in self.behavior_model.parameters()),
        )

    def test_neutral_ignores_even_malformed_behavior(self) -> None:
        poison = torch.full((1,), float("nan"))
        torch.testing.assert_close(
            self.neutral(self.traffic, self.mask, poison),
            self.neutral(self.traffic, self.mask), rtol=0, atol=0,
        )

    def test_missing_behavior_degrades_exactly_to_neutral(self) -> None:
        torch.testing.assert_close(
            self.behavior_model(self.traffic, self.mask),
            self.neutral(self.traffic, self.mask), rtol=0, atol=0,
        )

    def test_nonzero_gradient_reaches_behavior_columns(self) -> None:
        scores = self.behavior_model(self.traffic, self.mask, self.behavior)
        scores.square().mean().backward()
        gradient = self.behavior_model.movement_encoder[0].weight.grad[:, 10:]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0)

    def test_neutral_has_zero_behavior_column_gradient(self) -> None:
        self.neutral(self.traffic, self.mask, self.behavior).square().mean().backward()
        gradient = self.neutral.movement_encoder[0].weight.grad[:, 10:]
        self.assertEqual(float(gradient.abs().sum()), 0)

    def test_shared_movement_order_equivariance(self) -> None:
        order = torch.tensor([3, 1, 5, 0, 2, 4])
        torch.testing.assert_close(
            self.neutral(self.traffic[:, order], self.mask[:, :, order]),
            self.neutral(self.traffic, self.mask), rtol=1e-5, atol=1e-6,
        )

    def test_phase_order_equivariance(self) -> None:
        order = torch.tensor([2, 0, 3, 1])
        torch.testing.assert_close(
            self.neutral(self.traffic, self.mask[:, order]),
            self.neutral(self.traffic, self.mask)[:, order], rtol=1e-5, atol=1e-6,
        )

    def test_padding_does_not_change_existing_action_values(self) -> None:
        original = self.neutral(self.traffic, self.mask)
        pad = torch.zeros(16, 2, 6, dtype=torch.bool)
        scores = self.neutral(self.traffic, torch.cat((self.mask, pad), dim=1))
        torch.testing.assert_close(original, scores[:, :4], rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.isneginf(scores[:, 4:]).all())

    def test_single_phase_is_supported(self) -> None:
        scores = self.neutral(self.traffic, self.mask[:, :1])
        self.assertEqual(tuple(scores.shape), (16, 1))
        self.assertTrue(torch.isfinite(scores).all())

    def test_rejects_no_legal_phase(self) -> None:
        with self.assertRaises(ValueError):
            self.neutral(self.traffic, torch.zeros_like(self.mask))

    def test_rejects_nonboolean_masks(self) -> None:
        with self.assertRaises(ValueError):
            self.neutral(self.traffic, self.mask.float())

    def test_rejects_nonfinite_traffic(self) -> None:
        self.traffic[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.neutral(self.traffic, self.mask)

    def test_rejects_bad_behavior_in_enabled_arm(self) -> None:
        with self.assertRaises(ValueError):
            self.behavior_model(self.traffic, self.mask, self.behavior[:, :1])

    def test_one_synthetic_optimizer_update_changes_values(self) -> None:
        optimizer = torch.optim.Adam(self.behavior_model.parameters(), lr=0.001)
        before = self.behavior_model(self.traffic, self.mask, self.behavior).detach()
        loss = (self.behavior_model(self.traffic, self.mask, self.behavior) - 1).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        after = self.behavior_model(self.traffic, self.mask, self.behavior).detach()
        self.assertTrue(torch.isfinite(after).all())
        self.assertGreater(float((after - before).abs().max()), 0)


if __name__ == "__main__":
    unittest.main()
