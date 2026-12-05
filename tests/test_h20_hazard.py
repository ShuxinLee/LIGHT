"""Check interval-event and right-censor likelihood conventions."""
import math
import unittest
import torch
from scripts.run_h20_predictive_gate import hazard_nll


class HazardTests(unittest.TestCase):
    def test_event_and_censor_likelihood(self):
        logits = torch.tensor([[math.log(3.), 0.], [math.log(3.), 0.]])
        value = hazard_nll(logits, torch.tensor([1, 1]), torch.tensor([True, False]))
        self.assertAlmostEqual(float(value), (-math.log(.75) - math.log(.25)) / 2, places=6)

    def test_unobserved_future_has_no_effect(self):
        a = hazard_nll(torch.tensor([[0., 100.]]), torch.tensor([1]), torch.tensor([False]))
        b = hazard_nll(torch.tensor([[0., -100.]]), torch.tensor([1]), torch.tensor([False]))
        self.assertEqual(float(a), float(b))

    def test_zero_exposure_is_zero(self):
        value = hazard_nll(torch.zeros(1, 20), torch.tensor([0]), torch.tensor([False]))
        self.assertEqual(float(value), 0.)


if __name__ == "__main__":
    unittest.main()
