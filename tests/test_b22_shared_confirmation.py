from __future__ import annotations

import unittest

from scripts import run_b22_shared_confirmation as confirm


class B22SharedConfirmationTests(unittest.TestCase):
    def test_registered_name(self) -> None:
        self.assertEqual(confirm.run_name("shared_ppo_lc", 1121), "b22_confirm_shared_ppo_lc_s1121")

    def test_confirmation_matrix_is_frozen(self) -> None:
        self.assertEqual(confirm.SEEDS, (1121, 1122, 1123))
        self.assertEqual(set(confirm.METHODS), {"ppo", "shared_ppo_lc"})
        self.assertEqual(
            {confirm.run_name(method, seed) for method in confirm.METHODS for seed in confirm.SEEDS},
            {
                "b22_confirm_ppo_s1121",
                "b22_confirm_ppo_s1122",
                "b22_confirm_ppo_s1123",
                "b22_confirm_shared_ppo_lc_s1121",
                "b22_confirm_shared_ppo_lc_s1122",
                "b22_confirm_shared_ppo_lc_s1123",
            },
        )


if __name__ == "__main__":
    unittest.main()
