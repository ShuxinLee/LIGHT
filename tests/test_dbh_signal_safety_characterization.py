"""Reproduce an existing safety defect; passing these tests does NOT certify safety."""

import unittest

from scripts.audit_dbh_signal_execution_safety import audit, characterize_switch


class ExistingSafetyCharacterizationTests(unittest.TestCase):
    def test_existing_switch_bypasses_preparation(self) -> None:
        result = characterize_switch(10, 0, 1)
        self.assertTrue(result["direct_green_switch"])
        self.assertFalse(result["yellow_preparation_called"])
        self.assertEqual(result["timer_after"], 11)

    def test_existing_hold_is_not_a_switch(self) -> None:
        self.assertFalse(characterize_switch(10, 1, 1)["direct_green_switch"])

    def test_initial_switch_uses_preparation(self) -> None:
        result = characterize_switch(0, 0, 1)
        self.assertTrue(result["yellow_preparation_called"])
        self.assertFalse(result["direct_green_switch"])

    def test_source_not_changed_and_causation_not_claimed(self) -> None:
        result = audit()
        self.assertEqual(result["status"], "CONFIRMED_YELLOW_PREPARATION_BYPASS")
        self.assertTrue(result["source_unchanged"])
        self.assertFalse(result["collision_causation_proven"])


if __name__ == "__main__":
    unittest.main()
