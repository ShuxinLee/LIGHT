"""H33 software fixtures only; no traffic or control-benefit evidence."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from utils.traffic.service_deficit_ppo import (
    GovernorInfeasible, GovernorSettings, MovementStatus, PolicyReceipt,
    QueueVehicle, ServiceClock, ServiceDeficitModel, clipped_policy_loss,
    common_service_features, governor_mask, label_urgency,
    masked_distribution, permute_current_vehicles,
)


SETTINGS = GovernorSettings(10.0, 120.0, 0.9)


def movement(name: str = "m", actions: tuple[int, ...] = (0,), *,
             protected: tuple[int, ...] | None = None, queue: int = 1,
             age: float = 0.0, stopped: float = 0.0,
             occupancy: float = 0.2) -> MovementStatus:
    return MovementStatus(name, actions, actions if protected is None else protected,
                          queue, age, stopped, occupancy)


class ClockTests(unittest.TestCase):
    def test_observation_starts_as_lower_bound(self) -> None:
        clock = ServiceClock(["a"])
        self.assertEqual(clock.observe(150, {"a": 3}, {"a": 0}), {"a": 0})
        self.assertEqual(clock.observe(160, {"a": 4}, {"a": 0}), {"a": 10})

    def test_green_is_not_an_event_reset(self) -> None:
        clock = ServiceClock(["a"])
        for now in (0, 10, 20, 130):
            age = clock.observe(now, {"a": 2}, {"a": 0})["a"]
        self.assertEqual(age, 130)

    def test_discharge_resets_persistent_demand(self) -> None:
        clock = ServiceClock(["a"])
        clock.observe(0, {"a": 5}, {"a": 0})
        self.assertEqual(clock.observe(125, {"a": 4}, {"a": 1})["a"], 0)
        self.assertEqual(clock.observe(130, {"a": 4}, {"a": 0})["a"], 5)

    def test_empty_then_new_queue_is_not_historical_wait(self) -> None:
        clock = ServiceClock(["a"])
        clock.observe(0, {"a": 1}, {"a": 0})
        clock.observe(20, {"a": 0}, {"a": 0})
        self.assertEqual(clock.observe(100, {"a": 8}, {"a": 0})["a"], 0)

    def test_mapping_time_and_counts_fail_closed(self) -> None:
        for args in ((1, {"b": 1}, {"a": 0}),
                     (1, {"a": -1}, {"a": 0}),
                     (1, {"a": True}, {"a": 0}),
                     (float("nan"), {"a": 1}, {"a": 0})):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ServiceClock(["a"]).observe(*args)
        clock = ServiceClock(["a"])
        clock.observe(1, {"a": 1}, {"a": 0})
        with self.assertRaises(ValueError):
            clock.observe(1, {"a": 1}, {"a": 0})

    def test_episode_clocks_are_separate(self) -> None:
        a, b = ServiceClock(["m"]), ServiceClock(["m"])
        a.observe(0, {"m": 2}, {"m": 0})
        a.observe(100, {"m": 2}, {"m": 0})
        self.assertEqual(b.observe(0, {"m": 2}, {"m": 0})["m"], 0)


class GovernorTests(unittest.TestCase):
    def test_receiver_excludes_all_service_actions(self) -> None:
        result = governor_mask([movement(actions=(1, 3), occupancy=0.9)], 0, 10, SETTINGS)
        self.assertEqual(result.allowed, (True, False, True, False))

    def test_empty_queue_does_not_create_exclusion(self) -> None:
        result = governor_mask([movement(queue=0, occupancy=1)], 0, 10, SETTINGS)
        self.assertEqual(result.allowed, (True,) * 4)

    def test_minimum_actual_green(self) -> None:
        result = governor_mask([movement()], 2, 9.5, SETTINGS)
        self.assertEqual(result.allowed, (False, False, True, False))
        self.assertEqual(result.reason, "MINIMUM_ACTUAL_GREEN")

    def test_dwell_receiver_conflict_stops(self) -> None:
        with self.assertRaisesRegex(GovernorInfeasible, "DWELL_RECEIVER_CONFLICT"):
            governor_mask([movement(occupancy=1)], 0, 3, SETTINGS)

    def test_yellow_target_is_not_overwritten(self) -> None:
        result = governor_mask([movement(age=130)], 1, 0, SETTINGS, yellow_target=3)
        self.assertEqual(result.allowed, (False, False, False, True))
        with self.assertRaisesRegex(GovernorInfeasible, "YELLOW_TARGET_RECEIVER_CONFLICT"):
            governor_mask([movement(actions=(3,), occupancy=1)], 1, 0, SETTINGS, yellow_target=3)

    def test_overdue_requires_protected_not_permissive(self) -> None:
        result = governor_mask([movement(actions=(0, 1, 2, 3), protected=(2,), age=120)], 0, 10, SETTINGS)
        self.assertEqual(result.allowed, (False, False, True, False))

    def test_oldest_then_identity_tie_rule(self) -> None:
        values = [movement("b", (1,), age=121), movement("a", (2,), age=121)]
        self.assertEqual(governor_mask(values, 0, 10, SETTINGS).urgent_movement, "a")
        values.append(movement("c", (3,), age=122))
        self.assertEqual(governor_mask(values, 0, 10, SETTINGS).urgent_movement, "c")

    def test_unprotected_overdue_is_infeasible(self) -> None:
        with self.assertRaisesRegex(GovernorInfeasible, "HAS_NO_PROTECTED_ACTION"):
            governor_mask([movement(actions=(0, 1, 2, 3), protected=(), age=120)], 0, 10, SETTINGS)

    def test_no_support_is_not_fail_open(self) -> None:
        with self.assertRaisesRegex(GovernorInfeasible, "ALL_RECEIVERS_EXCLUDED"):
            governor_mask([movement(actions=(0, 1, 2, 3), occupancy=1)], 0, 10, SETTINGS)
        with self.assertRaisesRegex(GovernorInfeasible, "NOT_RECEIVABLE"):
            governor_mask([movement("a", (0,), age=120, occupancy=1), movement("b", (1,))], 1, 10, SETTINGS)

    def test_settings_and_attribution_validation(self) -> None:
        with self.assertRaises(ValueError):
            GovernorSettings(10, 5, 0.9)
        with self.assertRaises(ValueError):
            movement(actions=(0,), protected=(1,))
        with self.assertRaises(ValueError):
            governor_mask([movement(), movement()], 0, 10, SETTINGS)


class FeatureTests(unittest.TestCase):
    def test_common_maxima_and_caps(self) -> None:
        values = [movement("a", (0, 2), age=240, stopped=30, occupancy=1.1),
                  movement("b", (0,), age=60, stopped=180), movement("c", (1,), queue=0)]
        np.testing.assert_allclose(common_service_features(values, SETTINGS),
                                   [[1, 1, 1], [0, 0, 0], [1, .25, 1], [0, 0, 0]])

    def test_label_contrast_and_missing_denominator(self) -> None:
        values = [QueueVehicle("a", (0,), 120, 0), QueueVehicle("b", (0,), 60, 2),
                  QueueVehicle("c", (0,), 120, None)]
        expected = np.zeros((4, 3))
        expected[0] = [1 / 6, -1 / 6, 0]
        np.testing.assert_allclose(label_urgency(values, 120), expected, atol=1e-8)

    def test_missing_labels_exact_zero(self) -> None:
        values = [QueueVehicle("a", (0, 1, 2, 3), 200, None)]
        self.assertTrue(np.array_equal(label_urgency(values, 120), np.zeros((4, 3))))
        self.assertTrue(np.array_equal(label_urgency([], 120), np.zeros((4, 3))))

    def test_causal_clock_zero_and_duration_cap(self) -> None:
        self.assertTrue(np.array_equal(label_urgency([QueueVehicle("a", (0,), 0, 1)], 120), np.zeros((4, 3))))
        np.testing.assert_array_equal(label_urgency([QueueVehicle("a", (0,), 120, 1)], 120),
                                      label_urgency([QueueVehicle("a", (0,), 1000, 1)], 120))

    def test_permutation_preserves_physics_missing_and_multiset(self) -> None:
        values = [QueueVehicle(str(i), (i % 4,), i * 10, None if i == 3 else i % 3) for i in range(12)]
        other = permute_current_vehicles(values, np.random.default_rng(33100))
        self.assertEqual(sorted(v.style for v in values if v.style is not None),
                         sorted(v.style for v in other if v.style is not None))
        for a, b in zip(values, other):
            self.assertEqual((a.vehicle, a.service_actions, a.stopped_seconds_observed, a.style is None),
                             (b.vehicle, b.service_actions, b.stopped_seconds_observed, b.style is None))

    def test_invalid_labels_and_duplicate_vehicle_rejected(self) -> None:
        with self.assertRaises(ValueError):
            QueueVehicle("a", (0,), 1, True)
        value = QueueVehicle("a", (0,), 1, 0)
        with self.assertRaises(ValueError):
            label_urgency([value, value], 120)


class PolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(33100)

    def test_masked_probability_and_sampling(self) -> None:
        logits = torch.tensor([[0., 100., 1., 100.]])
        distribution = masked_distribution(logits, torch.tensor([[True, False, True, False]]))
        expected = torch.tensor([[1 / (1 + np.e), 0, np.e / (1 + np.e), 0]])
        torch.testing.assert_close(distribution.probs, expected.to(torch.float32))
        self.assertTrue(set(distribution.sample((1000,)).flatten().tolist()) <= {0, 2})

    def test_masked_logits_have_zero_gradient(self) -> None:
        logits = torch.tensor([[0., 8., 1., 9.]], requires_grad=True)
        distribution = masked_distribution(logits, torch.tensor([[True, False, True, False]]))
        (-distribution.log_prob(torch.tensor([0]))).backward()
        self.assertEqual(float(logits.grad[0, 1]), 0)
        self.assertEqual(float(logits.grad[0, 3]), 0)

    def test_singleton_policy_gradient_is_zero(self) -> None:
        logits = torch.randn(1, 4, requires_grad=True)
        loss = clipped_policy_loss(logits, torch.tensor([[False, True, False, False]]),
                                   torch.tensor([1]), torch.zeros(1), torch.tensor([4.]), .2)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_clipped_loss_matches_hand_arithmetic(self) -> None:
        logits = torch.log(torch.tensor([[.4, .1, .4, .1], [.4, .1, .4, .1]]))
        mask = torch.tensor([[True, False, True, False]] * 2)
        loss = clipped_policy_loss(logits, mask, torch.tensor([0, 2]),
                                   torch.log(torch.tensor([.25, .25])), torch.tensor([2., -3.]), .2)
        self.assertAlmostEqual(float(loss), -min(2 * 2, 1.2 * 2) / 2 - min(2 * -3, 1.2 * -3) / 2, places=6)

    def test_receipt_is_independent_of_later_live_mutation(self) -> None:
        common, behavior, mask = [0.] * 28, [0.] * 12, [True, False, True, False]
        receipt = PolicyReceipt.capture(common, behavior, mask, 2, -1.0)
        common[0], behavior[0], mask[2] = 99, 99, False
        self.assertEqual(receipt.common[0], 0)
        self.assertEqual(receipt.behavior[0], 0)
        self.assertTrue(receipt.mask[2])

    def test_invalid_support_and_executed_actions_rejected(self) -> None:
        with self.assertRaises(ValueError):
            masked_distribution(torch.zeros(1, 4), torch.zeros(1, 4, dtype=torch.bool))
        with self.assertRaises(ValueError):
            clipped_policy_loss(torch.zeros(1, 4), torch.tensor([[True, False, True, False]]),
                                torch.tensor([1]), torch.zeros(1), torch.ones(1), .2)


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(33100)
        self.neutral = ServiceDeficitModel(16, 128, behavior_enabled=False)
        self.behavior = ServiceDeficitModel(16, 128, behavior_enabled=True)
        self.behavior.load_state_dict(self.neutral.state_dict())
        self.common, self.style = torch.randn(8, 28), torch.randn(8, 12)

    def test_equal_initial_weights_outputs_and_nominal_capacity(self) -> None:
        for key, value in self.neutral.state_dict().items():
            torch.testing.assert_close(value, self.behavior.state_dict()[key], rtol=0, atol=0)
        for a, b in zip(self.neutral(self.common, self.style), self.behavior(self.common, self.style)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in self.neutral.parameters()), 42629)
        self.assertEqual(sum(p.numel() for p in self.behavior.parameters()), 42629)

    def test_common_critic_cannot_read_style(self) -> None:
        self.behavior.behavior_in.weight.data.fill_(.1)
        a = self.behavior(self.common, self.style)[1]
        b = self.behavior(self.common, self.style + 100)[1]
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_missing_style_exact_neutral_fallback_after_projection_update(self) -> None:
        self.neutral.behavior_in.weight.data.fill_(.2)
        self.behavior.load_state_dict(self.neutral.state_dict())
        for a, b in zip(self.neutral(self.common, self.style), self.behavior(self.common, torch.zeros_like(self.style))):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_actual_software_adam_updates_behavior_only_when_enabled(self) -> None:
        for model, enabled in ((self.neutral, False), (self.behavior, True)):
            optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
            logits, value = model(self.common, self.style)
            actions = torch.arange(8) % 4
            mask = torch.ones(8, 4, dtype=torch.bool)
            old = masked_distribution(logits, mask).log_prob(actions).detach()
            loss = clipped_policy_loss(logits, mask, actions, old, torch.arange(8.) - 3, .2)
            loss = loss + .5 * (value - 1).square().mean()
            optimizer.zero_grad()
            loss.backward()
            nonzero = bool(model.behavior_in.weight.grad.abs().sum() > 0)
            self.assertEqual(nonzero, enabled)
            optimizer.step()
            self.assertTrue(optimizer.state)
            self.assertEqual(bool(model.behavior_in.weight.abs().sum() > 0), enabled)

    def test_input_shape_and_nonfinite_checks(self) -> None:
        with self.assertRaises(ValueError):
            self.behavior(torch.zeros(1, 16), torch.zeros(1, 12))
        with self.assertRaises(ValueError):
            self.behavior(torch.zeros(1, 28), torch.full((1, 12), float("nan")))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
