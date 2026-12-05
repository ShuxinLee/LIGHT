"""Deterministic software fixtures, never traffic-effectiveness measurements."""

from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from utils.traffic.reference_pareto_dynamics import (
    JointCandidate, ResponseModel, ResponseSettings, calibrate_error_radius,
    fit_nested_models, select_joint_actions,
)


class ResponseFixtures(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = ResponseSettings()
        rng = np.random.default_rng(901)
        self.x = rng.normal(size=(80, 12))
        self.z = rng.normal(size=(80, 6))
        self.y = np.column_stack((self.x[:, 0] + self.z[:, 0],
                                  self.x[:, 1] - self.z[:, 1], self.x[:, 2]))
        self.neutral, self.behavior = fit_nested_models(self.x, self.z, self.y, self.settings)

    def test_parameter_slots_are_small_and_nominally_matched(self) -> None:
        self.assertEqual(self.neutral.parameter_slots, 57)
        self.assertEqual(self.behavior.parameter_slots, 57)

    def test_common_weights_are_exactly_identical(self) -> None:
        np.testing.assert_array_equal(self.neutral.common_weights, self.behavior.common_weights)

    def test_neutral_optional_coefficients_are_zero(self) -> None:
        self.assertFalse(self.neutral.behavior_fitted)
        np.testing.assert_array_equal(self.neutral.behavior_weights, np.zeros((6, 3)))

    def test_missing_label_is_exact_neutral_fallback(self) -> None:
        np.testing.assert_array_equal(self.behavior.predict(self.x[0], self.z[0]),
                                      self.neutral.predict(self.x[0]))

    def test_missing_behavior_file_is_exact_neutral_fallback(self) -> None:
        np.testing.assert_array_equal(self.behavior.predict(self.x[0], None, labels_available=True),
                                      self.neutral.predict(self.x[0]))

    def test_fit_without_labels_keeps_base_running(self) -> None:
        neutral, optional = fit_nested_models(self.x, None, self.y, self.settings)
        np.testing.assert_array_equal(neutral.predict(self.x[0]), optional.predict(self.x[0]))

    def test_insufficient_known_style_rows_do_not_invent_labels(self) -> None:
        known = np.zeros(80, dtype=bool)
        known[:20] = True
        z = self.z.copy()
        z[~known] = np.nan
        neutral, optional = fit_nested_models(self.x, z, self.y, self.settings, labels_available=known)
        self.assertFalse(optional.behavior_fitted)
        np.testing.assert_array_equal(neutral.common_weights, optional.common_weights)

    def test_unknown_rows_can_be_missing_when_known_subset_is_sufficient(self) -> None:
        known = np.ones(80, dtype=bool)
        known[-10:] = False
        z = self.z.copy()
        z[~known] = np.nan
        _, optional = fit_nested_models(self.x, z, self.y, self.settings, labels_available=known)
        self.assertTrue(optional.behavior_fitted)

    def test_optional_fit_changes_known_prediction(self) -> None:
        self.assertFalse(np.allclose(self.behavior.predict(self.x[0], self.z[0], labels_available=True),
                                     self.neutral.predict(self.x[0])))

    def test_zero_behavior_features_have_no_optional_effect(self) -> None:
        np.testing.assert_array_equal(self.behavior.predict(self.x[0], np.zeros(6), labels_available=True),
                                      self.neutral.predict(self.x[0]))

    def test_nonboolean_inference_flag_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.behavior.predict(self.x[0], self.z[0], labels_available=1)

    def test_unknown_style_payload_is_not_read(self) -> None:
        np.testing.assert_array_equal(self.behavior.predict(self.x[0], [float("nan")]),
                                      self.neutral.predict(self.x[0]))

    def test_fit_is_deterministic(self) -> None:
        n, b = fit_nested_models(self.x, self.z, self.y, self.settings)
        np.testing.assert_array_equal(n.common_weights, self.neutral.common_weights)
        np.testing.assert_array_equal(b.behavior_weights, self.behavior.behavior_weights)

    def test_fit_does_not_mutate_data(self) -> None:
        x, z, y = self.x.copy(), self.z.copy(), self.y.copy()
        fit_nested_models(self.x, self.z, self.y, self.settings)
        np.testing.assert_array_equal(self.x, x)
        np.testing.assert_array_equal(self.z, z)
        np.testing.assert_array_equal(self.y, y)

    def test_coefficients_are_copied_and_read_only(self) -> None:
        common = np.zeros((13, 3))
        model = ResponseModel(self.settings, common, np.zeros((6, 3)))
        common[0, 0] = 9
        self.assertEqual(model.common_weights[0, 0], 0)
        with self.assertRaises(ValueError):
            model.common_weights[0, 0] = 1

    def test_signed_paired_targets_are_not_clipped(self) -> None:
        n, _ = fit_nested_models(np.zeros((80, 12)), None, -np.ones((80, 3)), self.settings)
        self.assertTrue(np.all(n.predict(np.zeros(12)) < 0))

    def test_bad_training_shapes_rejected(self) -> None:
        for x, z, y in ((self.x[:, :11], self.z, self.y),
                        (self.x, self.z[:, :5], self.y), (self.x, self.z, self.y[:79])):
            with self.assertRaises(ValueError):
                fit_nested_models(x, z, y, self.settings)

    def test_nonfinite_known_features_rejected(self) -> None:
        z = self.z.copy()
        z[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_nested_models(self.x, z, self.y, self.settings)

    def test_missing_targets_are_rejected_not_imputed(self) -> None:
        y = self.y.copy()
        y[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_nested_models(self.x, self.z, y, self.settings)

    def test_insufficient_fit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fit_nested_models(self.x[:63], self.z[:63], self.y[:63], self.settings)

    def test_nonboolean_availability_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fit_nested_models(self.x, self.z, self.y, self.settings, labels_available=np.ones(80))

    def test_fixed_quantile_order_statistic(self) -> None:
        zero = ResponseModel(self.settings, np.zeros((13, 3)), np.zeros((6, 3)))
        errors = np.tile(np.arange(80)[:, None], (1, 3))
        radius = calibrate_error_radius(zero, np.zeros((80, 12)), errors)
        np.testing.assert_array_equal(radius, [71, 71, 71])

    def test_calibration_does_not_update_coefficients(self) -> None:
        before = self.behavior.behavior_weights.copy()
        calibrate_error_radius(self.behavior, self.x, self.y, self.z,
                               labels_available=np.ones(80, dtype=bool))
        np.testing.assert_array_equal(before, self.behavior.behavior_weights)

    def test_small_calibration_rejected(self) -> None:
        with self.assertRaises(ValueError):
            calibrate_error_radius(self.neutral, self.x[:63], self.y[:63])

    def test_invalid_settings_rejected(self) -> None:
        for change in ({"traffic_dim": 0}, {"behavior_dim": True},
                       {"ridge_lambda": 0}, {"ridge_lambda": float("nan")},
                       {"calibration_quantile": 0}, {"calibration_quantile": 1.1}):
            with self.assertRaises(ValueError):
                ResponseSettings(**change)


class JointGateFixtures(unittest.TestCase):
    def setUp(self) -> None:
        self.reference = (0,) * 16
        self.counts = (4,) * 16
        self.good = JointCandidate("joint", (1,) * 16, (-2.0, -0.02, -3.0),
                                   (0.5, 0.005, 0.5), True, True)

    def choose(self, *candidates: JointCandidate):
        return select_joint_actions(self.reference, candidates, self.counts)

    def test_empty_candidate_set_is_exact_reference(self) -> None:
        choice = self.choose()
        self.assertFalse(choice.accepted)
        self.assertEqual(choice.actions, self.reference)

    def test_joint_positive_improvement_passes_only_predicted_gate(self) -> None:
        choice = self.choose(self.good)
        self.assertTrue(choice.accepted)
        self.assertEqual(choice.actions, (1,) * 16)
        self.assertIn("NOT_PHYSICAL_SAFETY_CERTIFICATE", choice.reason)

    def test_queue_gain_delay_loss_is_rejected(self) -> None:
        self.assertFalse(self.choose(replace(self.good, predicted_delta=(-2, 0.02, -3))).accepted)

    def test_delay_gain_queue_loss_is_rejected(self) -> None:
        self.assertFalse(self.choose(replace(self.good, predicted_delta=(2, -0.02, -3))).accepted)

    def test_native_cost_increase_is_rejected(self) -> None:
        self.assertFalse(self.choose(replace(self.good, predicted_delta=(-2, -0.02, 3))).accepted)

    def test_uncertain_tradeoff_is_not_accepted_on_point_estimate(self) -> None:
        self.assertFalse(self.choose(replace(self.good, error_radius=(0.5, 0.03, 0.5))).accepted)

    def test_unknown_support_is_rejected(self) -> None:
        self.assertFalse(self.choose(replace(self.good, support_verified=False)).accepted)

    def test_receiving_space_failure_is_rejected(self) -> None:
        self.assertFalse(self.choose(replace(self.good, receiving_feasible=False)).accepted)

    def test_each_joint_action_contains_every_intersection(self) -> None:
        with self.assertRaises(ValueError):
            self.choose(replace(self.good, actions=(1,)))

    def test_illegal_fractional_boolean_phases_rejected(self) -> None:
        for action in (4, -1, 1.5, True):
            with self.assertRaises(ValueError):
                self.choose(replace(self.good, actions=(action,) + (1,) * 15))

    def test_same_reference_cannot_fabricate_increment(self) -> None:
        self.assertFalse(self.choose(replace(self.good, actions=self.reference)).accepted)

    def test_zero_queue_or_delay_gain_does_not_pass(self) -> None:
        for upper in ((0, -1, -1), (-1, 0, -1)):
            self.assertFalse(self.choose(replace(self.good, predicted_delta=upper,
                                                 error_radius=(0, 0, 0))).accepted)

    def test_bad_predictions_and_negative_error_radius_rejected(self) -> None:
        for change in ({"predicted_delta": (float("nan"), -1, -1)},
                       {"error_radius": (-1, 0, 0)}, {"error_radius": (0, float("inf"), 0)}):
            with self.assertRaises(ValueError):
                self.choose(replace(self.good, **change))

    def test_duplicate_candidate_ids_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.choose(self.good, self.good)

    def test_native_cost_then_delay_ranking_is_order_independent(self) -> None:
        first = replace(self.good, candidate_id="a", predicted_delta=(-8, -0.02, -2))
        second = replace(self.good, candidate_id="b", predicted_delta=(-2, -0.015, -4))
        self.assertEqual(self.choose(first, second).candidate_id, "b")
        self.assertEqual(self.choose(second, first).candidate_id, "b")

    def test_action_lexicographic_tie_rule(self) -> None:
        other = replace(self.good, candidate_id="b", actions=(2,) * 16)
        self.assertEqual(self.choose(other, self.good).candidate_id, "joint")

    def test_inputs_are_not_mutated(self) -> None:
        actions = list(self.reference)
        before = actions.copy()
        select_joint_actions(actions, [self.good], self.counts)
        self.assertEqual(actions, before)

    def test_no_automatic_native_action_redefinition(self) -> None:
        with self.assertRaises(ValueError):
            select_joint_actions((4,) * 16, [], self.counts)

    def test_invalid_cardinality_or_tolerance_rejected(self) -> None:
        for counts, epsilon in (((), 1e-9), ((True,) * 16, 1e-9),
                                (self.counts, -1), (self.counts, float("nan"))):
            with self.assertRaises(ValueError):
                select_joint_actions(self.reference, [], counts, epsilon=epsilon)


if __name__ == "__main__":
    unittest.main()
