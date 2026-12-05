import math
import unittest
import torch
from utils.behavior.startup_likelihood import interval_nll


class LikelihoodTests(unittest.TestCase):
    def parameters(self):
        return torch.tensor([[0., math.log(math.expm1(.95))]], dtype=torch.float64, requires_grad=True)

    def test_half_cdf_mass(self):
        value = interval_nll(self.parameters(), torch.tensor([0.]), torch.tensor([1.]), torch.tensor([True]))
        self.assertAlmostEqual(float(value), math.log(2), places=8)

    def test_right_censor_half_survival(self):
        value = interval_nll(self.parameters(), torch.tensor([1.]), torch.tensor([0.]), torch.tensor([False]))
        self.assertAlmostEqual(float(value), math.log(2), places=8)

    def test_zero_exposure(self):
        p = self.parameters()
        value = interval_nll(p, torch.tensor([0.]), torch.tensor([0.]), torch.tensor([False]))
        value.backward()
        self.assertEqual(float(value), 0.)
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_finite_tail_gradients(self):
        p = self.parameters()
        value = interval_nll(p, torch.tensor([10.]), torch.tensor([10.5]), torch.tensor([True]))
        value.backward()
        self.assertTrue(torch.isfinite(value))
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_invalid_interval_rejected(self):
        with self.assertRaises(ValueError):
            interval_nll(self.parameters(), torch.tensor([1.]), torch.tensor([1.]), torch.tensor([True]))


if __name__ == "__main__":
    unittest.main()
