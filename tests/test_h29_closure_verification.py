"""Independent closure arithmetic fixtures; no traffic or training claims."""

from __future__ import annotations

import unittest

from scripts.verify_h29_failure_review_outputs_v1 import equal, improvement, number, paired_statistics


class ClosureVerificationTests(unittest.TestCase):
    def test_missing_is_not_zero(self) -> None:
        self.assertIsNone(number(''))
        self.assertFalse(equal(None, 0))

    def test_directions(self) -> None:
        self.assertAlmostEqual(improvement(9, 10, 'queue'), 10)
        self.assertAlmostEqual(improvement(11, 10, 'throughput'), 10)

    def test_invalid_reference(self) -> None:
        self.assertIsNone(improvement(1, 0, 'delay'))
        self.assertIsNone(improvement(None, 3, 'queue'))

    def test_partial_pair_cannot_be_three_seed_mean(self) -> None:
        self.assertEqual(paired_statistics([1, 2]), (None, None))
        self.assertEqual(paired_statistics([1, 2, None]), (None, None))

    def test_complete_sample_std(self) -> None:
        self.assertEqual(paired_statistics([1, 2, 3]), (2, 1))

    def test_mean_of_paired_rates_not_grand_mean_ratio(self) -> None:
        values = [improvement(1, 2, 'queue'), improvement(9, 10, 'queue'), improvement(90, 100, 'queue')]
        mean, _ = paired_statistics(values)
        self.assertAlmostEqual(mean, 70 / 3)
        self.assertNotAlmostEqual(mean, improvement(100, 112, 'queue'))


if __name__ == '__main__':
    unittest.main()
