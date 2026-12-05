"""H32 fixtures are software evidence, never simulation effectiveness."""

from __future__ import annotations

from copy import deepcopy
import unittest
import numpy as np
import torch

from utils.traffic.pareto_asymmetric_ppo import (
    LocalParetoModel, NetworkParetoModel, clipped_surrogates, common_descent,
    guarded_transaction, permute_current_labels, vector_gae,
)


def equal_nested(a: object, b: object) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal_nested(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(equal_nested(x, y) for x, y in zip(a, b))
    return a == b


class ParetoSoftwareTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(32100)
        torch.set_num_threads(1)
        self.model = LocalParetoModel(12, hidden=8, behavior_enabled=True)
        self.x = torch.rand(6, 12)
        self.b = torch.zeros(6, 4, 3); self.b[..., 0] = 1
        self.mask = torch.ones(6, 4, dtype=torch.bool)
        self.actor = torch.optim.Adam(self.model.actor_parameters(), lr=.0003)
        self.critic = torch.optim.Adam(self.model.critic_parameters(), lr=.0003)

    def closures(self, *, reward_opposed: bool = False) -> tuple:
        old_logits = self.model(self.x, self.b, self.mask)[0].detach()
        actions = torch.zeros(len(self.x), dtype=torch.long)
        old_logp = old_logits.log_softmax(-1)[:, 0]
        advantages = torch.ones(len(self.x), 3)
        if not reward_opposed:
            advantages[:, 0] = -1
        def policy() -> tuple:
            logits = self.model(self.x, self.b, self.mask)[0]
            return clipped_surrogates(logits, actions, old_logp, advantages), logits
        def value() -> torch.Tensor:
            values = self.model(self.x, self.b, self.mask)[1]
            return (values - values.detach() - 1).square().mean()
        return policy, value

    def prime(self) -> None:
        for optimizer, parameters in ((self.actor, self.model.actor_parameters()),
                                      (self.critic, self.model.critic_parameters())):
            optimizer.zero_grad()
            sum(p.square().sum() for p in parameters).backward()
            optimizer.step()
        self.assertTrue(self.actor.state and self.critic.state)

    def assert_rollback(self, policy: object, value: object, **bounds: float) -> dict:
        model = deepcopy(self.model.state_dict())
        actor, critic = deepcopy(self.actor.state_dict()), deepcopy(self.critic.state_dict())
        result = guarded_transaction(self.model, self.actor, self.critic, policy, value, **bounds)
        self.assertFalse(result["committed"])
        self.assertTrue(equal_nested(model, self.model.state_dict()))
        self.assertTrue(equal_nested(actor, self.actor.state_dict()))
        self.assertTrue(equal_nested(critic, self.critic.state_dict()))
        return result

    def test_initial_common_weights_outputs(self) -> None:
        neutral = LocalParetoModel(12, hidden=8)
        neutral.load_state_dict(self.model.state_dict())
        for a, b in zip(neutral(self.x), self.model(self.x, self.b, self.mask)):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(sum(p.numel() for p in neutral.parameters()),
                         sum(p.numel() for p in self.model.parameters()))

    def test_style_critic_only(self) -> None:
        with torch.no_grad():
            self.model.style_value.weight.copy_(torch.arange(36).reshape(3, 12) / 100)
        other = self.b.roll(1, -1)
        a, va = self.model(self.x, self.b, self.mask)
        b, vb = self.model(self.x, other, self.mask)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(va, vb))

    def test_missing_exact_zero(self) -> None:
        with torch.no_grad(): self.model.style_value.weight.fill_(.1)
        a = self.model(self.x)
        b = self.model(self.x, self.b, torch.zeros_like(self.mask))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))

    def test_unavailable_nan_ignored(self) -> None:
        missing = torch.full_like(self.b, float("nan"))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(
            self.model(self.x), self.model(self.x, missing, torch.zeros_like(self.mask)))))

    def test_available_nan_rejected(self) -> None:
        bad = self.b.clone(); bad[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError): self.model(self.x, bad, self.mask)

    def test_probabilities_validated(self) -> None:
        with self.assertRaises(ValueError): self.model(self.x, self.b + .1, self.mask)

    def test_physical_shape(self) -> None:
        with self.assertRaises(ValueError): self.model(torch.zeros(2, 11))

    def test_signed_delay_prediction(self) -> None:
        with torch.no_grad(): self.model.critic[-1].bias[2] = -100
        self.assertTrue(torch.all(self.model(self.x)[1][:, 2] < 0))
        self.assertTrue(torch.all(self.model(self.x)[1][:, 1] >= 0))

    def test_network16_four_original_actions(self) -> None:
        model = NetworkParetoModel(12)
        logits, values = model(torch.zeros(2, 16, 12))
        self.assertEqual(logits.shape, (2, 16, 4))
        self.assertEqual(values.shape, (2, 16, 3))
        self.assertEqual(len({id(node.actor[0].weight) for node in model.nodes}), 16)

    def test_network_missing_node_rejected(self) -> None:
        with self.assertRaises(ValueError): NetworkParetoModel(12)(torch.zeros(2, 15, 12))

    def test_actor_critic_disjoint(self) -> None:
        self.assertFalse({id(p) for p in self.model.actor_parameters()} &
                         {id(p) for p in self.model.critic_parameters()})

    def test_label_permutation_current_multiset(self) -> None:
        labels = torch.tensor([0, 1, 2, -1, 0, 2])
        mask = labels >= 0
        result = permute_current_labels(labels, mask, generator=torch.Generator().manual_seed(32100))
        self.assertTrue(torch.equal(result[~mask], labels[~mask]))
        self.assertTrue(torch.equal(result[mask].sort().values, labels[mask].sort().values))

    def test_label_permutation_empty(self) -> None:
        labels = torch.tensor([-1, -1])
        self.assertTrue(torch.equal(labels, permute_current_labels(labels, labels >= 0,
                             generator=torch.Generator().manual_seed(32100))))

    def test_invalid_current_label_rejected(self) -> None:
        with self.assertRaises(ValueError): permute_current_labels(torch.tensor([3]),
            torch.tensor([True]), generator=torch.Generator())

    def test_gae_explicit(self) -> None:
        signal = torch.tensor([[1., 2., -.2], [3., 4., -.4]], dtype=torch.float64)
        zero = torch.zeros_like(signal)
        a, target = vector_gae(signal, zero, zero, torch.tensor([False, True]),
                               gamma=.9, gae_lambda=.8)
        self.assertTrue(torch.allclose(a[0], signal[0] + .72 * signal[1]))
        self.assertTrue(torch.equal(a, target))

    def test_terminal_zero_bootstrap(self) -> None:
        signal = torch.tensor([[1., 2., -.2]])
        a, _ = vector_gae(signal, torch.zeros_like(signal), torch.ones_like(signal),
                           torch.tensor([True]))
        self.assertTrue(torch.equal(a, signal))

    def test_rollout_cutoff_bootstraps(self) -> None:
        signal = torch.tensor([[1., 2., -.2]])
        a, _ = vector_gae(signal, torch.zeros_like(signal), torch.ones_like(signal),
                           torch.tensor([False]))
        self.assertTrue(torch.allclose(a, signal + .99))

    def test_gae_detached(self) -> None:
        signal = torch.ones(2, 3, requires_grad=True)
        a, target = vector_gae(signal, signal, signal, torch.tensor([False, True]))
        self.assertFalse(a.requires_grad or target.requires_grad)

    def test_negative_queue_rejected(self) -> None:
        bad = torch.tensor([[1., -1., -.5]])
        with self.assertRaises(ValueError): vector_gae(bad, bad, bad, torch.tensor([True]))

    def test_nonboolean_terminal_rejected(self) -> None:
        signal = torch.ones(1, 3)
        with self.assertRaises(ValueError): vector_gae(signal, signal, signal, torch.tensor([1]))

    def test_surrogates_manual_clipping(self) -> None:
        logits = torch.zeros(1, 4, dtype=torch.float64)
        old_logp = torch.tensor([float(torch.tensor(.125).log())], dtype=torch.float64)
        adv = torch.tensor([[1., 1., -1.]], dtype=torch.float64)
        got = clipped_surrogates(logits, torch.tensor([0]), old_logp, adv)
        torch.testing.assert_close(got, torch.tensor([-1.2, 2., -1.2], dtype=torch.float64),
                                   atol=1e-6, rtol=0)

    def test_old_policy_and_advantages_detached(self) -> None:
        logits = torch.zeros(2, 4, requires_grad=True)
        old = torch.full((2,), -1.38629, requires_grad=True)
        advantage = torch.ones(2, 3, requires_grad=True)
        clipped_surrogates(logits, torch.tensor([0, 1]), old, advantage).sum().backward()
        self.assertIsNone(old.grad); self.assertIsNone(advantage.grad)

    def test_illegal_action_rejected(self) -> None:
        with self.assertRaises(ValueError): clipped_surrogates(
            torch.zeros(1, 4), torch.tensor([4]), torch.zeros(1), torch.ones(1, 3))

    def test_orthogonal_direction(self) -> None:
        d = common_descent(torch.tensor([1., 0.]), torch.tensor([0., 1.]))
        self.assertEqual(d.weight, .5)
        self.assertTrue(torch.equal(d.vector, torch.tensor([.5, .5])))

    def test_opposed_abstains(self) -> None:
        d = common_descent(torch.tensor([1., 0.]), torch.tensor([-1., 0.]))
        self.assertFalse(torch.any(d.vector))
        self.assertEqual(d.status, "ABSTAIN_NO_STRICT_COMMON_DESCENT")

    def test_positive_scale_invariant(self) -> None:
        a, b = torch.tensor([1., 3.]), torch.tensor([2., 1.])
        torch.testing.assert_close(common_descent(a, b).vector,
                                   common_descent(100 * a, .2 * b).vector)

    def test_parallel_direction(self) -> None:
        d = common_descent(torch.tensor([2., 0.]), torch.tensor([3., 0.]))
        self.assertEqual(d.status, "DIRECTION_ONLY"); self.assertEqual(d.weight, .5)

    def test_zero_gradient_abstains(self) -> None:
        self.assertEqual(common_descent(torch.zeros(2), torch.ones(2)).status,
                         "ABSTAIN_ZERO_COST_GRADIENT")

    def test_nonfinite_gradient_rejected(self) -> None:
        with self.assertRaises(ValueError): common_descent(torch.tensor([float("nan")]), torch.ones(1))

    def test_real_update_commits(self) -> None:
        policy, value = self.closures()
        before = deepcopy(self.model.state_dict())
        result = guarded_transaction(self.model, self.actor, self.critic, policy, value)
        self.assertTrue(result["committed"], result)
        self.assertFalse(equal_nested(before, self.model.state_dict()))
        self.assertTrue(self.actor.state and self.critic.state)
        self.assertTrue(all(result["checks"].values()))

    def test_opposed_reward_full_nonempty_rollback(self) -> None:
        self.prime()
        self.assert_rollback(*self.closures(reward_opposed=True))

    def test_adam_momentum_actual_displacement_guard(self) -> None:
        policy, value = self.closures()
        parameters = list(self.model.actor_parameters())
        gradient = torch.autograd.grad(policy()[0][1], parameters)
        for p, g in zip(parameters, gradient):
            p.grad = -100 * g
        self.actor.step()
        self.critic.zero_grad(); value().backward(); self.critic.step()
        result = self.assert_rollback(*self.closures())
        self.assertFalse(result["checks"]["actual_queue_descent"])

    def test_kl_rejection_restores_nonempty_state(self) -> None:
        self.prime()
        for group in self.actor.param_groups: group["lr"] = .1
        result = self.assert_rollback(*self.closures(), max_kl=1e-12)
        self.assertFalse(result["checks"]["kl_bound"])

    def test_nonfinite_value_rollback(self) -> None:
        self.prime()
        policy, _ = self.closures()
        self.assert_rollback(policy, lambda: torch.tensor(float("nan"), requires_grad=True))

    def test_post_step_exception_rollback(self) -> None:
        self.prime()
        policy, value = self.closures()
        calls = [0]
        def broken() -> tuple:
            calls[0] += 1
            if calls[0] == 2: raise RuntimeError("fixture after tentative step")
            return policy()
        result = self.assert_rollback(broken, value)
        self.assertIn("RuntimeError", result["exception"])

    def test_guard_positive_finite_bounds(self) -> None:
        with self.assertRaises(ValueError): guarded_transaction(
            self.model, self.actor, self.critic, *self.closures(), max_kl=0)

    def test_optimizer_ownership(self) -> None:
        wrong = torch.optim.Adam(self.model.parameters())
        with self.assertRaises(ValueError): guarded_transaction(
            self.model, wrong, self.critic, *self.closures())

    def test_queue_increase_rejected(self) -> None:
        self.prime()
        policy, value = self.closures()
        calls = [0]
        def increased() -> tuple:
            loss, logits = policy(); calls[0] += 1
            if calls[0] == 2: loss = loss + torch.tensor([0., 100., 0.])
            return loss, logits
        result = self.assert_rollback(increased, value)
        self.assertFalse(result["checks"]["sampled_queue_nonincrease"])

    def test_entropy_rejection(self) -> None:
        policy, value = self.closures()
        calls = [0]
        def collapse() -> tuple:
            loss, logits = policy(); calls[0] += 1
            if calls[0] == 2: logits = logits + torch.tensor([100., 0., 0., 0.])
            return loss, logits
        result = self.assert_rollback(collapse, value, max_kl=1000)
        self.assertFalse(result["checks"]["entropy_bound"])


if __name__ == "__main__":
    unittest.main()
