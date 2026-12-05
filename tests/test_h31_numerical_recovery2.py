"""All 47 prior assertions unchanged, plus three exact-tying fixtures."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from tests import test_h31_numerical_recovery1 as preceding_tests
from utils.traffic.reference_constrained_variational import EStepResult
from utils.traffic.reference_constrained_variational_recovery2 import solve_distribution_recovery2


class TyingTests(unittest.TestCase):
    def setUp(self) -> None:
        case = preceding_tests.BoundaryTests()
        case.setUp()
        self.args = dict(case.inputs)
        for key in ("anchor", "reward_values", "cost_values"):
            self.args[key] = np.repeat(self.args[key], 2, axis=0)

    def test_weighted_duplicates_same_target_and_objective(self) -> None:
        a = solve_distribution_recovery2(**dict(self.args, weights=np.array([.25, .75])))
        b = solve_distribution_recovery2(**dict(self.args, weights=np.array([.75, .25])))
        self.assertIsNotNone(a.target, a.message)
        self.assertIsNotNone(b.target, b.message)
        np.testing.assert_array_equal(a.target[0], a.target[1])
        np.testing.assert_array_equal(a.target, b.target)
        self.assertAlmostEqual(a.reward_objective, b.reward_objective, places=12)

    def test_zero_weight_duplicate(self) -> None:
        a = solve_distribution_recovery2(**dict(self.args, weights=np.array([0., 1.])))
        self.assertIsNotNone(a.target, a.message)
        self.assertLessEqual(a.kl, .02 + 1e-7)
        np.testing.assert_array_equal(a.target[0], a.target[1])

    def test_near_identical_not_merged(self) -> None:
        args = dict(self.args)
        args["reward_values"] = args["reward_values"].copy()
        args["reward_values"][1, 0] += 1e-12
        marker = EStepResult("ABSTAIN", None, None, None, None, None, "test marker")
        with patch("utils.traffic.reference_constrained_variational_recovery2.solve_distribution_recovery1", return_value=marker) as wrapped:
            result = solve_distribution_recovery2(**args)
        self.assertEqual(result.message, "test marker")
        self.assertEqual(wrapped.call_args.args[0].shape, (2, 4))


def load_tests(loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None) -> unittest.TestSuite:
    # Route the unchanged assertions to the registered new solver, never edit old files.
    preceding_tests.solve_distribution_recovery1 = solve_distribution_recovery2
    tests.addTests(loader.loadTestsFromModule(preceding_tests))
    return tests


if __name__ == "__main__":
    unittest.main()
