import unittest

import numpy as np

from utils.behavior.network_behavior_service_prior import (
    LOGIT_COEFFICIENT,
    standardized_behavior_prior,
)


class B28NetworkBehaviorServicePriorTest(unittest.TestCase):
    def test_standardization_matches_frozen_formula(self) -> None:
        pressure = [5.0, 2.0, 0.0, 4.0]
        service = [0.5, 1.0, 1.4, 1.2]
        raw = np.asarray(pressure) * (np.asarray(service) - 1.0)
        expected = (raw - raw.mean()) / raw.std()
        np.testing.assert_allclose(
            standardized_behavior_prior(pressure, service), expected, atol=1e-12
        )

    def test_zero_variance_returns_zero_vector(self) -> None:
        np.testing.assert_array_equal(
            standardized_behavior_prior([0, 0, 0, 0], [0, 1, 2, 3]),
            np.zeros(4),
        )

    def test_coefficient_is_frozen(self) -> None:
        self.assertEqual(LOGIT_COEFFICIENT, 0.25)

    def test_invalid_shapes_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            standardized_behavior_prior([1, 2], [1])


if __name__ == "__main__":
    unittest.main()
