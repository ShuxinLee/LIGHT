from __future__ import annotations

import unittest

from scripts.analyze_b24_phase_behavior_screen import lower_gain
from scripts.run_b24_phase_behavior_screen import METHODS, SEEDS, run_name


class B24ScreenTests(unittest.TestCase):
    def test_frozen_matrix(self) -> None:
        self.assertEqual(SEEDS, (1231, 1232, 1233))
        self.assertEqual(set(METHODS), {"ppo", "pbr_ppo"})
        self.assertEqual(len({run_name(method, seed) for method in METHODS for seed in SEEDS}), 6)

    def test_lower_gain(self) -> None:
        self.assertAlmostEqual(lower_gain(10.0, 9.0), 10.0)


if __name__ == "__main__":
    unittest.main()
