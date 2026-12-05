"""Preserved H31 regression plus bounded source-only boundary fixtures."""

from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from tests import test_h31_reference_constrained_variational as original_tests
from utils.traffic.reference_constrained_variational import EStepResult
from utils.traffic.reference_constrained_variational_recovery1 import solve_distribution_recovery1

ROOT = Path(__file__).resolve().parents[1]


class BoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        review = ROOT / "outputs/behavior_signal_summary/dbh_h31/architecture_review_v1/independent_review.json"
        self.z = json.loads(review.read_text())["numerical_fixtures"][1]
        self.inputs = {"anchor": np.array(self.z["anchor"])[None],
                       "reward_values": np.array(self.z["reward"])[None],
                       "cost_values": np.array(self.z["cost"])[None],
                       "cost_bounds": np.array(self.z["bounds"]),
                       "estimates_validated": True, "kl_budget": 0.02}

    def test_original_failure_preserved(self) -> None:
        self.assertEqual(self.z["production_status"], "ABSTAIN")
        self.assertTrue(self.z["oracle_success"])

    def test_exact_boundary_primal_dual(self) -> None:
        result = solve_distribution_recovery1(**self.inputs)
        self.assertIsNotNone(result.target, result.message)
        self.assertIn("inactive-KL LP", result.message)
        self.assertLessEqual(result.kl, 0.02 + 1e-7)
        self.assertLess(abs(result.dual_gap), 1e-6)
        self.assertAlmostEqual(result.reward_objective, 0.6990076305944166, places=10)
        np.testing.assert_allclose(result.predicted_costs, self.inputs["cost_bounds"], atol=1e-10)

    def test_weighted_multiple_states(self) -> None:
        args = dict(self.inputs)
        for key in ("anchor", "reward_values", "cost_values"):
            args[key] = np.repeat(args[key], 2, axis=0)
        args["weights"] = np.array([0.25, 0.75])
        result = solve_distribution_recovery1(**args)
        self.assertIsNotNone(result.target, result.message)
        self.assertEqual(result.target.shape, (2, 4))
        self.assertLessEqual(result.kl, 0.02 + 1e-7)
        self.assertLess(abs(result.dual_gap), 1e-6)

    def test_unvalidated_support_not_recovered(self) -> None:
        args = dict(self.inputs, estimates_validated=False)
        self.assertIsNone(solve_distribution_recovery1(**args).target)

    def test_zero_kl_handling_unchanged(self) -> None:
        args = dict(self.inputs, kl_budget=0)
        result = solve_distribution_recovery1(**args)
        self.assertEqual(result.status, "ANCHOR_ONLY")
        np.testing.assert_array_equal(result.target, args["anchor"])

    def test_impossible_cost_not_recovered(self) -> None:
        args = dict(self.inputs, cost_values=np.ones((1, 2, 4)), cost_bounds=np.zeros(2))
        self.assertIsNone(solve_distribution_recovery1(**args).target)

    def test_nonfinite_rejected(self) -> None:
        args = dict(self.inputs, reward_values=np.ones((1, 4)) * np.nan)
        with self.assertRaises(ValueError):
            solve_distribution_recovery1(**args)

    def test_lp_outside_kl_not_projected(self) -> None:
        abstain = EStepResult("ABSTAIN", None, None, None, None, None,
                              "dual did not converge; no relaxed substitute")
        args = dict(self.inputs, cost_bounds=np.ones(2) * 10)
        with patch("utils.traffic.reference_constrained_variational_recovery1.solve_distribution", return_value=abstain):
            result = solve_distribution_recovery1(**args)
        self.assertIsNone(result.target)
        self.assertGreater(result.kl, 0.02)

    def test_original_success_unchanged(self) -> None:
        from utils.traffic.reference_constrained_variational import solve_distribution
        args = dict(anchor=np.full((1, 4), .25), reward_values=np.array([[0., 3., 2., 1.]]),
                    cost_values=np.array([[[0., 2., 0., 1.], [0., 0., 2., 1.]]]),
                    cost_bounds=np.array([.85, .85]), estimates_validated=True, kl_budget=.15)
        a, b = solve_distribution(**args), solve_distribution_recovery1(**args)
        self.assertEqual(a.message, b.message)
        np.testing.assert_array_equal(a.target, b.target)

    def test_zero_support_not_created_by_lp(self) -> None:
        abstain = EStepResult("ABSTAIN", None, None, None, None, None,
                              "dual did not converge; no relaxed substitute")
        args = dict(anchor=np.array([[1., 0., 0., 0.]]), reward_values=np.array([[0., 100., 100., 100.]]),
                    cost_values=np.zeros((1, 2, 4)), cost_bounds=np.zeros(2),
                    estimates_validated=True, kl_budget=.02)
        with patch("utils.traffic.reference_constrained_variational_recovery1.solve_distribution", return_value=abstain):
            result = solve_distribution_recovery1(**args)
        self.assertIsNotNone(result.target, result.message)
        np.testing.assert_array_equal(result.target, args["anchor"])


def load_tests(loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None) -> unittest.TestSuite:
    tests.addTests(loader.loadTestsFromModule(original_tests))
    return tests


if __name__ == "__main__":
    unittest.main()
