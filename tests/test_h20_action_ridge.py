import unittest
import numpy as np
from scripts.fit_h20_action_value import fit_ridge


class RidgeTests(unittest.TestCase):
    def test_closed_form_and_zero_column(self) -> None:
        x = np.array([[1., 0.], [2., 0.], [3., 0.]])
        y = np.array([1., 2., 3.])
        scale, w = fit_ridge(x, y)
        z = x[:, 0]/scale[0]
        self.assertAlmostEqual(w[0], z@y/(z@z+1))
        self.assertEqual(scale[1], 1)
        self.assertEqual(w[1], 0)

    def test_training_scale_only(self) -> None:
        x = np.eye(4)
        scale, w = fit_ridge(x, np.arange(4.))
        before = scale.copy()
        _ = np.ones((2,4))*1000 / scale @ w
        np.testing.assert_array_equal(scale, before)


if __name__ == '__main__':
    unittest.main()
