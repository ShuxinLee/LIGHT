import unittest
import torch
from utils.behavior.residual_service import ResidualServiceModel


class ResidualTests(unittest.TestCase):
    def test_zero_correction_and_update(self) -> None:
        torch.manual_seed(912)
        model = ResidualServiceModel()
        x = torch.randn(4, 11, 8)
        repeated = x[:, -1:].expand(-1, 11, -1)
        torch.testing.assert_close(model(x), model(repeated))
        p = model(x)
        self.assertTrue(bool((p > 0).all()))
        p.square().mean().backward()
        self.assertTrue(bool((model.correction.weight.grad != 0).any()))

    def test_nonfinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ResidualServiceModel()(torch.full((1, 11, 8), float('nan')))


if __name__ == '__main__':
    unittest.main()
