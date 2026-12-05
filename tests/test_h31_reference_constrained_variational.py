"""Synthetic algebra tests only; no measured traffic or behavior efficacy."""

from __future__ import annotations

from copy import deepcopy
import itertools
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
import torch
from torch import Tensor

from utils.traffic.reference_constrained_variational import (
    PhaseVariationalModel, guarded_actor_step, solve_distribution, weighted_kl)


class DistributionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.p = np.full((1, 4), 0.25)
        self.r = np.array([[0., 3., 2., 1.]])
        self.c = np.array([[[0., 2., 0., 1.], [0., 0., 2., 1.]]])
        self.bounds = np.array([0.85, 0.85])

    def solve(self, **overrides: object):
        inputs = dict(anchor=self.p, reward_values=self.r, cost_values=self.c,
                      cost_bounds=self.bounds, estimates_validated=True, kl_budget=0.15)
        inputs.update(overrides)
        return solve_distribution(**inputs)

    def test_two_cost_primal_feasibility(self) -> None:
        result = self.solve()
        self.assertEqual(result.status, "ESTIMATED_FEASIBLE", result.message)
        self.assertIsNotNone(result.target)
        self.assertTrue(np.all(result.target >= 0))
        np.testing.assert_allclose(result.target.sum(1), 1, atol=1e-10)
        np.testing.assert_array_less(np.array(result.predicted_costs), self.bounds + 1e-7)
        self.assertLessEqual(result.kl, 0.15 + 1e-7)

    def test_both_constraints_change_unconstrained_target(self) -> None:
        constrained = self.solve()
        free = self.solve(cost_bounds=np.array([10., 10.]))
        self.assertIsNotNone(free.target)
        self.assertIsNotNone(constrained.target)
        self.assertLess(constrained.target[0, 1], free.target[0, 1])
        self.assertGreater(free.predicted_costs[0], self.bounds[0])

    def test_against_independent_primal_slsqp(self) -> None:
        result = self.solve()
        p, r, c = self.p[0], self.r[0], self.c[0]
        def kl(q: np.ndarray) -> float:
            return float(np.sum(xlogy(q, q) - q * np.log(p)))
        primal = minimize(lambda q: -float(q @ r), p.copy(), method="SLSQP",
                          bounds=[(1e-12, 1)] * 4,
                          constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1},
                                       {"type": "ineq", "fun": lambda q: self.bounds - c @ q},
                                       {"type": "ineq", "fun": lambda q: 0.15 - kl(q)}],
                          options={"ftol": 1e-12, "maxiter": 400})
        self.assertTrue(primal.success, primal.message)
        self.assertIsNotNone(result.target)
        self.assertAlmostEqual(float(primal.x @ r), result.reward_objective, places=6)

    def test_against_discrete_simplex_enumeration(self) -> None:
        result = self.solve()
        best = -np.inf
        for a, b, c in itertools.product(range(26), repeat=3):
            d = 25 - a - b - c
            if d < 0:
                continue
            q = np.array([a, b, c, d]) / 25
            cost = self.c[0] @ q
            kl = float(np.sum(xlogy(q, q) - q * np.log(self.p[0])))
            if np.all(cost <= self.bounds + 1e-12) and kl <= 0.15:
                best = max(best, float(q @ self.r[0]))
        self.assertTrue(np.isfinite(best))
        self.assertIsNotNone(result.reward_objective)
        self.assertGreaterEqual(result.reward_objective + 1e-7, best)
        self.assertLess(result.reward_objective - best, 0.2)

    def test_zero_kl_keeps_anchor(self) -> None:
        result = self.solve(kl_budget=0)
        self.assertEqual(result.status, "ANCHOR_ONLY")
        np.testing.assert_array_equal(result.target, self.p)

    def test_zero_kl_infeasible_anchor_abstains(self) -> None:
        self.assertIsNone(self.solve(kl_budget=0, cost_bounds=np.array([0., 0.])).target)

    def test_cost_infeasible_abstains(self) -> None:
        result = self.solve(cost_values=np.ones((1, 2, 4)), cost_bounds=np.zeros(2))
        self.assertEqual(result.status, "ABSTAIN")
        self.assertIsNone(result.target)

    def test_unvalidated_support_abstains(self) -> None:
        self.assertIsNone(self.solve(estimates_validated=False).target)

    def test_zero_support_not_created(self) -> None:
        result = self.solve(anchor=np.array([[0.5, 0.5, 0., 0.]]), cost_bounds=np.array([2., 2.]))
        self.assertIsNotNone(result.target, result.message)
        np.testing.assert_array_equal(result.target[0, 2:], np.zeros(2))

    def test_constant_reward_no_false_gain(self) -> None:
        result = self.solve(reward_values=np.ones((1, 4)))
        self.assertIsNotNone(result.target)
        self.assertAlmostEqual(result.reward_objective, 1)

    def test_multi_state_weighted_cost(self) -> None:
        result = self.solve(anchor=np.tile(self.p, (16, 1)), reward_values=np.tile(self.r, (16, 1)),
                            cost_values=np.tile(self.c, (16, 1, 1)),
                            weights=np.arange(1, 17) / np.arange(1, 17).sum())
        self.assertIsNotNone(result.target, result.message)
        self.assertEqual(result.target.shape, (16, 4))
        self.assertLessEqual(max(result.predicted_costs), 0.85 + 1e-7)

    def test_reward_offset_invariance(self) -> None:
        a, b = self.solve(), self.solve(reward_values=self.r + 17)
        self.assertIsNotNone(a.target)
        self.assertIsNotNone(b.target)
        np.testing.assert_allclose(a.target, b.target, atol=1e-6)

    def test_nonfinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.solve(reward_values=np.array([[np.nan, 1, 2, 3]]))

    def test_probability_normalization_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.solve(anchor=self.p * 0.9)

    def test_two_cost_shape_required(self) -> None:
        with self.assertRaises(ValueError):
            self.solve(cost_values=np.ones((1, 1, 4)))

    def test_native_four_action_shape_required(self) -> None:
        with self.assertRaises(ValueError):
            self.solve(anchor=np.ones((1, 3)) / 3)

    def test_negative_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.solve(cost_values=-self.c)

    def test_weight_normalization_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.solve(weights=np.array([1.00001]))

    def test_numerical_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.solve(kl_budget=-0.1)

    def test_solver_failure_not_marked_pass(self) -> None:
        with patch("utils.traffic.reference_constrained_variational.minimize") as fake:
            fake.return_value.success = False
            self.assertIsNone(self.solve().target)

    def test_kl_no_new_support(self) -> None:
        self.assertEqual(weighted_kl(np.array([[0., 1., 0., 0.]]),
                                     np.array([[1., 0., 0., 0.]]), np.ones(1)), np.inf)


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(31000)
        self.neutral = PhaseVariationalModel(behavior_enabled=False)
        torch.manual_seed(31000)
        self.behavior = PhaseVariationalModel(behavior_enabled=True)
        self.common = torch.randn(16, 4, 10)
        self.style = torch.randn(16, 4, 3)
        self.available = torch.ones(16, 4, dtype=torch.bool)

    def test_parameter_count(self) -> None:
        self.assertEqual(sum(p.numel() for p in self.neutral.parameters()), 432)
        self.assertEqual(sum(p.numel() for p in self.behavior.parameters()), 432)

    def test_common_parameters_byte_identical(self) -> None:
        for a, b in zip(self.neutral.parameters(), self.behavior.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_initial_logits_and_critics_identical(self) -> None:
        a = self.neutral(self.common)
        b = self.behavior(self.common, self.style, self.available)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))

    def test_native_actions_and_cost_output_shapes(self) -> None:
        logits, values = self.neutral(self.common)
        self.assertEqual(logits.shape, (16, 4))
        self.assertEqual(values.shape, (16, 4, 3))
        self.assertTrue(torch.all(values[..., 1:] > 0))

    def test_missing_labels_exact_common_fallback(self) -> None:
        with torch.no_grad():
            self.behavior.actor_style.weight.fill_(1)
            self.behavior.critic_style.weight.fill_(1)
        a = self.behavior(self.common)
        b = self.behavior(self.common, self.style, torch.zeros_like(self.available))
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))

    def test_invalid_labels_exact_common_fallback(self) -> None:
        a = self.behavior(self.common)
        b = self.behavior(self.common, self.style * torch.nan, self.available)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))

    def test_behavior_sensitivity_not_efficacy(self) -> None:
        with torch.no_grad():
            self.behavior.actor_style.weight.fill_(1)
        a, _ = self.behavior(self.common)
        b, _ = self.behavior(self.common, self.style, self.available)
        self.assertFalse(torch.equal(a, b))

    def test_phase_permutation_equivariance(self) -> None:
        order = [2, 0, 3, 1]
        a, v = self.behavior(self.common, self.style, self.available)
        b, u = self.behavior(self.common[:, order], self.style[:, order], self.available[:, order])
        self.assertTrue(torch.equal(a[:, order], b))
        self.assertTrue(torch.equal(v[:, order], u))

    def test_actor_and_critic_parameters_disjoint(self) -> None:
        actor = {id(p) for p in self.behavior.actor_parameters()}
        critic = {id(p) for p in self.behavior.critic_common.parameters()} | {
            id(p) for p in self.behavior.critic_style.parameters()}
        self.assertFalse(actor & critic)

    def test_wrong_feature_shape_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.neutral(torch.zeros(16, 4, 11))

    def test_nonfinite_physics_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.neutral(self.common * torch.nan)

    def test_explicit_label_mask_required(self) -> None:
        with self.assertRaises(ValueError):
            self.behavior(self.common, self.style)

    def step(self, *, learning_rate: float = 0.001, kl_budget: float = 0.1,
             bounds: Tensor | None = None) -> tuple[dict, torch.optim.Optimizer]:
        optimizer = torch.optim.Adam(self.behavior.actor_parameters(), lr=learning_rate)
        target = torch.zeros(16, 4); target[:, 1] = 1
        report = guarded_actor_step(self.behavior, optimizer, self.common, self.style,
                                    self.available, target, torch.full((16,), 1 / 16),
                                    torch.ones(2) * 10 if bounds is None else bounds,
                                    kl_budget=kl_budget)
        return report, optimizer

    def test_real_synthetic_actor_update_leaves_critic_unchanged(self) -> None:
        old_actor = deepcopy(self.behavior.actor_common.state_dict())
        old_critic = deepcopy(self.behavior.critic_common.state_dict())
        report, _ = self.step()
        self.assertTrue(report["accepted"])
        self.assertFalse(report["physical_safety_certified"])
        self.assertTrue(any(not torch.equal(v, self.behavior.actor_common.state_dict()[k])
                            for k, v in old_actor.items()))
        self.assertTrue(all(torch.equal(v, self.behavior.critic_common.state_dict()[k])
                            for k, v in old_critic.items()))

    def test_cost_rejection_rolls_back_weights_and_optimizer(self) -> None:
        before = deepcopy(self.behavior.state_dict())
        report, optimizer = self.step(bounds=torch.zeros(2))
        self.assertFalse(report["accepted"])
        self.assertTrue(all(torch.equal(v, self.behavior.state_dict()[k]) for k, v in before.items()))
        self.assertEqual(optimizer.state_dict()["state"], {})

    def test_kl_rejection_rolls_back(self) -> None:
        before = deepcopy(self.behavior.state_dict())
        report, _ = self.step(learning_rate=10, kl_budget=1e-12)
        self.assertFalse(report["accepted"])
        self.assertTrue(all(torch.equal(v, self.behavior.state_dict()[k]) for k, v in before.items()))

    def test_actor_optimizer_cannot_own_critic(self) -> None:
        optimizer = torch.optim.Adam(self.behavior.parameters())
        with self.assertRaises(ValueError):
            guarded_actor_step(self.behavior, optimizer, self.common, self.style,
                               self.available, torch.full((16, 4), 0.25),
                               torch.full((16,), 1 / 16), torch.ones(2) * 10)


if __name__ == "__main__":
    unittest.main()
