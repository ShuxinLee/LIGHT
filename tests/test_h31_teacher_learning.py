"""Fresh teacher primitives tested without traffic or heldout data."""

from __future__ import annotations

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils.traffic.h31_teacher_learning import (ScaledTeacherModel, frozen_return_scales,
    permuted_current_style, reference_returns, supervised_update)
from utils.traffic.h31_signed_returns import expected_return_targets


def equal_nested(a: object, b: object) -> bool:
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict): return isinstance(b, dict) and a.keys() == b.keys() and all(equal_nested(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return type(a) is type(b) and len(a) == len(b) and all(equal_nested(x, y) for x, y in zip(a, b))
    return a == b


class TeacherLearningTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(31003); torch.set_num_threads(1)
        self.model = ScaledTeacherModel(behavior_enabled=True, scales=[2., 20., 1.])
        self.x, self.b = torch.rand(6, 4, 10), torch.rand(6, 4, 3)
        self.mask = torch.ones(6, 4, dtype=torch.bool)
        self.actions = torch.tensor([0, 1, 2, 3, 0, 1])
        self.targets = torch.tensor([[-2., 5., -.1]] * 6)
        self.actor = torch.optim.Adam(self.model.actor_parameters(), lr=.001)
        self.critic = torch.optim.Adam(self.model.critic_parameters(), lr=.001)

    def raw(self) -> dict:
        lanes = {name: {'length': 100., 'limit': 10., 'speeds': []} for name in ('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h')}
        phases = [{'links': [[name, out]]} for name, out in zip(('a', 'b', 'c', 'd'), ('e', 'f', 'g', 'h'))]
        vehicles = [{'vehicle': str(i), 'style': i % 3, 'speed': 0., 'speed_ratio': 0., 'distance_ratio': .1,
                     'assignment': [{'pair': [name, out], 'weight': 1.}]} for i, (name, out) in enumerate(zip(('a', 'b', 'c', 'd'), ('e', 'f', 'g', 'h')))]
        return {'phases': phases, 'lanes': lanes, 'vehicles': vehicles, 'in_yellow': False, 'current_green': 0, 'phase_age': 10.}

    def test_reference_return_explicit_sums(self) -> None:
        signal = np.zeros((3, 16, 3)); signal[..., 0] = -2; signal[..., 1] = 5; signal[..., 2] = -.1
        result = reference_returns(signal)
        np.testing.assert_allclose(result[0], signal[0] + .99 * signal[1] + .99 ** 2 * signal[2], atol=1e-12, rtol=0)

    def test_reference_return_terminal_native(self) -> None:
        signal = np.zeros((2, 16, 3)); signal[-1, :, 2] = -.08
        np.testing.assert_array_equal(reference_returns(signal)[-1], signal[-1])

    def test_return_invalid_queue(self) -> None:
        value = np.zeros((3, 16, 3)); value[0, 0, 1] = -1
        with self.assertRaises(ValueError): reference_returns(value)

    def test_scales_native_signed(self) -> None:
        actual = frozen_return_scales(np.array([[-2., 20., -.1], [-4., 40., .2]]))
        np.testing.assert_array_equal(actual, [3., 30., 1.])

    def test_model432_and_same_initial(self) -> None:
        neutral = ScaledTeacherModel(behavior_enabled=False, scales=[2., 20., 1.])
        neutral.load_state_dict(self.model.state_dict())
        self.assertEqual(sum(p.numel() for p in neutral.parameters()), 432)
        for a, b in zip(neutral(self.x), self.model(self.x, self.b, self.mask)): self.assertTrue(torch.equal(a, b))

    def test_scaled_delay_negative(self) -> None:
        with torch.no_grad(): self.model.critic_common[-1].weight.zero_(); self.model.critic_common[-1].bias[2] = -.1
        self.assertTrue(torch.all(self.model(self.x)[1][..., 2] == -.1))

    def test_current_permutation_no_mutation(self) -> None:
        raw = self.raw(); original = deepcopy(raw)
        b1, m1 = permuted_current_style([raw], seed=31004, snapshot=0)
        b2, m2 = permuted_current_style([raw], seed=31004, snapshot=0)
        self.assertEqual(raw, original); np.testing.assert_array_equal(b1, b2); np.testing.assert_array_equal(m1, m2)

    def test_current_permutation_preserves_counts(self) -> None:
        raw = self.raw(); block, masks = permuted_current_style([raw], seed=31004, snapshot=0)
        original = np.bincount([v['style'] for v in raw['vehicles']], minlength=3)
        rebuilt = np.round((block[0] + 1 / 3).sum(0))
        np.testing.assert_array_equal(rebuilt, original); self.assertTrue(masks.all())

    def test_unknown_label_stays_zero(self) -> None:
        raw = self.raw(); raw['vehicles'][0]['style'] = None
        block, mask = permuted_current_style([raw], seed=31004, snapshot=0)
        np.testing.assert_array_equal(block[0, 0], [0, 0, 0]); self.assertFalse(mask[0, 0])

    def test_actual_supervised_optimizer_updates(self) -> None:
        before = deepcopy(self.model.state_dict())
        result = supervised_update(self.model, self.actor, self.critic, self.x, self.b, self.mask, self.actions, self.targets)
        self.assertTrue(np.isfinite(list(result.values())).all())
        self.assertFalse(equal_nested(before, self.model.state_dict()))
        self.assertTrue(self.actor.state_dict()['state']); self.assertTrue(self.critic.state_dict()['state'])

    def test_nonempty_both_optimizer_rollback(self) -> None:
        supervised_update(self.model, self.actor, self.critic, self.x, self.b, self.mask, self.actions, self.targets)
        before = deepcopy(self.model.state_dict()), deepcopy(self.actor.state_dict()), deepcopy(self.critic.state_dict())
        with patch.object(self.critic, 'step', side_effect=RuntimeError('injected failure')):
            with self.assertRaises(RuntimeError): supervised_update(self.model, self.actor, self.critic, self.x, self.b, self.mask, self.actions, self.targets)
        self.assertTrue(equal_nested(before[0], self.model.state_dict()))
        self.assertTrue(equal_nested(before[1], self.actor.state_dict())); self.assertTrue(equal_nested(before[2], self.critic.state_dict()))

    def test_wrong_optimizer_ownership(self) -> None:
        with self.assertRaises(ValueError):
            supervised_update(self.model, self.critic, self.actor, self.x, self.b, self.mask, self.actions, self.targets)

    def test_invalid_native_action(self) -> None:
        self.actions[0] = 4
        with self.assertRaises(ValueError): supervised_update(self.model, self.actor, self.critic, self.x, self.b, self.mask, self.actions, self.targets)

    def test_expected_policy_recurrence_matches_reference(self) -> None:
        signal = np.zeros((2, 16, 3)); signal[..., 1] = 2; signal[..., 2] = -.05
        mc = reference_returns(signal)
        nxt = torch.tensor(np.repeat(mc[1, :, None, :], 4, axis=1))
        pi = torch.zeros(16, 4, dtype=torch.float64); pi[:, 2] = 1
        value = expected_return_targets(torch.tensor(signal[0]), nxt, pi, torch.zeros(16, dtype=torch.bool))
        np.testing.assert_allclose(value.numpy(), mc[0], atol=1e-12, rtol=0)


if __name__ == '__main__': unittest.main()
