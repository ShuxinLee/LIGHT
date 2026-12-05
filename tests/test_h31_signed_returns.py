"""Registered synthetic signed-return tests; no traffic efficacy evidence."""

from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np
from scipy.special import xlogy
import torch

from utils.traffic.h31_signed_returns import (SignedPhaseVariationalModel,
    expected_return_targets, guarded_signed_actor_step, solve_signed_distribution)
from utils.traffic.reference_constrained_variational_recovery2 import solve_distribution_recovery2


def same_nested(left: object, right: object) -> bool:
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(same_nested(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(same_nested(a, b) for a, b in zip(left, right))
    return left == right


class SignedReturnsTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(31002)
        self.model = SignedPhaseVariationalModel(behavior_enabled=False).double()
        self.common = torch.randn(3, 4, 10, dtype=torch.float64)
        self.style = torch.randn(3, 4, 3, dtype=torch.float64)
        self.mask = torch.ones(3, 4, dtype=torch.bool)
        self.w = torch.full((3,), 1 / 3, dtype=torch.float64)
        self.p = np.full((1, 4), .25)
        self.r = np.array([[0., 1., 2., 3.]])
        self.c = np.array([[[1., 1., 1., 1.], [-.4, -.2, -.1, 0.]]])

    def test_parameter_budget(self) -> None:
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 432)

    def test_identical_initial_arms(self) -> None:
        other = SignedPhaseVariationalModel(behavior_enabled=True).double()
        other.load_state_dict(self.model.state_dict())
        for a, b in zip(self.model(self.common), other(self.common, self.style, self.mask)):
            self.assertTrue(torch.equal(a, b))

    def test_negative_delay_output(self) -> None:
        with torch.no_grad():
            self.model.critic_common[-1].weight.zero_()
            self.model.critic_common[-1].bias.copy_(torch.tensor([-2., 0., -.08], dtype=torch.float64))
        returns = self.model(self.common)[1]
        self.assertTrue(torch.all(returns[..., 0] == -2))
        self.assertTrue(torch.all(returns[..., 1] > 0))
        self.assertTrue(torch.all(returns[..., 2] == -.08))

    def test_positive_delay_output(self) -> None:
        with torch.no_grad():
            self.model.critic_common[-1].weight.zero_(); self.model.critic_common[-1].bias[2] = .6
        self.assertTrue(torch.all(self.model(self.common)[1][..., 2] == .6))

    def test_zero_delay_output(self) -> None:
        with torch.no_grad():
            self.model.critic_common[-1].weight.zero_(); self.model.critic_common[-1].bias[2] = 0
        self.assertTrue(torch.all(self.model(self.common)[1][..., 2] == 0))

    def test_missing_labels_exact_fallback(self) -> None:
        model = SignedPhaseVariationalModel(behavior_enabled=True).double()
        model.load_state_dict(self.model.state_dict())
        with torch.no_grad(): model.actor_style.weight.fill_(2); model.critic_style.weight.fill_(2)
        for a, b in zip(model(self.common), model(self.common, self.style, torch.zeros_like(self.mask))):
            self.assertTrue(torch.equal(a, b))

    def test_nonfinite_labels_fallback(self) -> None:
        model = SignedPhaseVariationalModel(behavior_enabled=True).double()
        model.load_state_dict(self.model.state_dict())
        style = self.style.clone(); style.fill_(float('nan'))
        for a, b in zip(model(self.common), model(self.common, style, self.mask)):
            self.assertTrue(torch.equal(a, b))

    def test_nonfinite_common_rejected(self) -> None:
        self.common[0, 0, 0] = float('nan')
        with self.assertRaises(ValueError): self.model(self.common)

    def test_wrong_action_count_rejected(self) -> None:
        with self.assertRaises(ValueError): self.model(torch.ones(1, 3, 10))

    def test_expected_next_policy_not_max(self) -> None:
        signal = torch.tensor([[2., 3., -.1]], dtype=torch.float64)
        values = torch.tensor([[[1., 2., -.2], [4., 5., -.3], [7., 8., .5], [10., 11., .4]]], dtype=torch.float64)
        policy = torch.tensor([[.1, .2, .3, .4]], dtype=torch.float64)
        actual = expected_return_targets(signal, values, policy, torch.tensor([False]))
        expected = signal.numpy() + .99 * np.einsum('na,nak->nk', policy.numpy(), values.numpy())
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-12, rtol=0)
        self.assertNotEqual(actual[0, 0].item(), 2 + .99 * 10)

    def test_terminal_zero_bootstrap_signed_labels(self) -> None:
        signals = torch.tensor([[1., 2., -.08]])
        actual = expected_return_targets(signals, torch.ones(1, 4, 3), torch.full((1, 4), .25), torch.tensor([True]))
        self.assertTrue(torch.equal(actual, signals))

    def test_targets_no_grad(self) -> None:
        signal = torch.tensor([[1., 2., -.1]], requires_grad=True)
        targets = expected_return_targets(signal, torch.ones(1, 4, 3, requires_grad=True), torch.full((1, 4), .25), torch.tensor([False]))
        self.assertFalse(targets.requires_grad)

    def test_invalid_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            expected_return_targets(torch.ones(1, 3), torch.ones(1, 4, 3), torch.ones(1, 4), torch.tensor([False]))

    def test_negative_queue_target_rejected(self) -> None:
        signal = torch.tensor([[1., -1., -.1]])
        with self.assertRaises(ValueError):
            expected_return_targets(signal, torch.ones(1, 4, 3), torch.full((1, 4), .25), torch.tensor([False]))

    def test_terminal_must_be_boolean(self) -> None:
        with self.assertRaises(ValueError):
            expected_return_targets(torch.ones(1, 3), torch.ones(1, 4, 3), torch.full((1, 4), .25), torch.tensor([1]))

    def test_signed_negative_bound(self) -> None:
        result = solve_signed_distribution(self.p, self.r, self.c, [1., -.17], estimates_validated=True)
        self.assertIsNotNone(result.target)
        original = np.einsum('nka,na->k', self.c, result.target)
        np.testing.assert_allclose(original, result.predicted_costs, atol=1e-12, rtol=0)
        self.assertLessEqual(result.predicted_costs[1], -.17 + 1e-7)

    def test_unvalidated_abstains(self) -> None:
        result = solve_signed_distribution(self.p, self.r, self.c, [1., -.17], estimates_validated=False)
        self.assertEqual(result.status, 'ABSTAIN'); self.assertIsNone(result.target)

    def test_impossible_signed_bound_abstains(self) -> None:
        result = solve_signed_distribution(self.p, self.r, self.c, [1., -.5], estimates_validated=True)
        self.assertEqual(result.status, 'ABSTAIN'); self.assertIsNone(result.target)

    def test_zero_kl_signed_anchor(self) -> None:
        result = solve_signed_distribution(self.p, self.r, self.c, [1., -.17], estimates_validated=True, kl_budget=0)
        self.assertEqual(result.status, 'ANCHOR_ONLY'); np.testing.assert_array_equal(result.target, self.p)

    def test_affine_translation_equivalence(self) -> None:
        first = solve_signed_distribution(self.p, self.r, self.c, [1., -.17], estimates_validated=True)
        shifted = self.c.copy(); shifted[:, 1] += .4
        second = solve_distribution_recovery2(self.p, self.r, shifted, [1., .23], estimates_validated=True)
        np.testing.assert_allclose(first.target, second.target, atol=1e-10, rtol=0)
        self.assertAlmostEqual(first.reward_objective, second.reward_objective, places=10)
        self.assertAlmostEqual(first.kl, second.kl, places=10)

    def test_weights_signed_original_reconstruction(self) -> None:
        c = np.repeat(self.c, 2, axis=0); p = np.repeat(self.p, 2, axis=0); r = np.repeat(self.r, 2, axis=0)
        result = solve_signed_distribution(p, r, c, [1., -.17], estimates_validated=True, weights=[.8, .2])
        np.testing.assert_allclose(result.predicted_costs, np.einsum('n,nka,na->k', [.8, .2], c, result.target), atol=1e-12, rtol=0)

    def test_forbidden_action_support_preserved(self) -> None:
        p = np.array([[.5, .5, 0., 0.]])
        result = solve_signed_distribution(p, self.r, self.c, [1., -.2], estimates_validated=True)
        self.assertIsNotNone(result.target); self.assertTrue(np.all(result.target[p == 0] == 0))

    def test_invalid_nonfinite_cost_rejected(self) -> None:
        self.c[0, 1, 1] = float('nan')
        with self.assertRaises(ValueError): solve_signed_distribution(self.p, self.r, self.c, [1., 0.], estimates_validated=True)

    def test_negative_queue_cost_rejected(self) -> None:
        self.c[0, 0, 0] = -1
        with self.assertRaises(ValueError): solve_signed_distribution(self.p, self.r, self.c, [1., 0.], estimates_validated=True)

    def actor_call(self, optimizer: torch.optim.Optimizer, bound: torch.Tensor, validated: bool = True) -> dict:
        target = torch.tensor([[.7, .1, .1, .1]] * 3, dtype=torch.float64)
        return guarded_signed_actor_step(self.model, optimizer, self.common, None, None, target, self.w, bound,
                                         estimates_validated=validated, kl_budget=.02)

    def test_guarded_signed_acceptance(self) -> None:
        with torch.no_grad():
            self.model.critic_common[-1].weight.zero_(); self.model.critic_common[-1].bias[2] = -.3
        optimizer = torch.optim.Adam(self.model.actor_parameters(), lr=1e-4)
        result = self.actor_call(optimizer, torch.tensor([2., -.2], dtype=torch.float64))
        self.assertTrue(result['accepted']); self.assertFalse(result['physical_safety_certified'])
        self.assertLess(result['proposed_costs'][1], 0)

    def test_nonempty_optimizer_and_model_rollback(self) -> None:
        optimizer = torch.optim.Adam(self.model.actor_parameters(), lr=1e-4)
        self.assertTrue(self.actor_call(optimizer, torch.tensor([100., 100.], dtype=torch.float64))['accepted'])
        self.assertTrue(optimizer.state_dict()['state'])
        before_model, before_optimizer = deepcopy(self.model.state_dict()), deepcopy(optimizer.state_dict())
        result = self.actor_call(optimizer, torch.tensor([0., -100.], dtype=torch.float64))
        self.assertFalse(result['accepted'])
        self.assertTrue(same_nested(before_model, self.model.state_dict()))
        self.assertTrue(same_nested(before_optimizer, optimizer.state_dict()))

    def test_critic_not_updated_by_actor(self) -> None:
        before = {n: p.clone() for n, p in self.model.state_dict().items() if n.startswith('critic')}
        self.actor_call(torch.optim.Adam(self.model.actor_parameters(), lr=1e-4), torch.tensor([100., 100.], dtype=torch.float64))
        for name, value in before.items(): self.assertTrue(torch.equal(value, self.model.state_dict()[name]))

    def test_unvalidated_actor_exact_noop(self) -> None:
        optimizer = torch.optim.Adam(self.model.actor_parameters(), lr=1e-4)
        before = deepcopy(self.model.state_dict())
        result = self.actor_call(optimizer, torch.tensor([100., 100.], dtype=torch.float64), False)
        self.assertEqual(result['status'], 'ABSTAIN_UNVALIDATED_ESTIMATES')
        self.assertTrue(same_nested(before, self.model.state_dict())); self.assertFalse(optimizer.state_dict()['state'])

    def test_actor_cannot_own_critic(self) -> None:
        with self.assertRaises(ValueError):
            self.actor_call(torch.optim.Adam(self.model.parameters()), torch.tensor([100., 100.], dtype=torch.float64))

    def test_kl_rebuilt_original_units(self) -> None:
        result = solve_signed_distribution(self.p, self.r, self.c, [1., -.17], estimates_validated=True)
        q = result.target
        kl = float(np.sum(xlogy(q, q) - q * np.log(self.p)))
        self.assertAlmostEqual(kl, result.kl, places=10); self.assertLessEqual(kl, .02 + 1e-7)


if __name__ == '__main__': unittest.main()
