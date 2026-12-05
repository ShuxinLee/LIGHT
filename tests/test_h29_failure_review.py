"""Fixtures for incomplete evidence accounting, not traffic performance tests."""

from __future__ import annotations

import unittest

from scripts.audit_h29_failure_review_v1 import classify, complete_mean, gain


class FailureReviewTests(unittest.TestCase):
    def fixture(self) -> tuple[dict, dict, str]:
        name = 'h29e_bh_apc_ddqn_train1823_test1923'
        full = {'passed': False, 'checks': {name + ':completed': False, name + ':runtime_available': False,
                'paired_initial_Q:1823': False, 'all15_complete': False, 'hash:source': True},
                'counts': {f'run{i}': {} for i in range(14)},
                'safety_qualified': {'h29e_bh_apc_ddqn_train1821_test1921': False,
                                     'h29e_apc_ddqn_train1821_test1921': False}}
        return full, {'passed': True}, name

    def test_lower_metric_direction(self) -> None:
        self.assertEqual(gain(90, 100, 'queue'), 10)

    def test_throughput_direction(self) -> None:
        self.assertEqual(gain(110, 100, 'throughput'), 10)

    def test_missing_or_invalid_denominator_not_invented(self) -> None:
        self.assertIsNone(gain(None, 10, 'queue'))
        self.assertIsNone(gain(10, 0, 'delay'))

    def test_missing_seed_prevents_paired_mean(self) -> None:
        self.assertIsNone(complete_mean([10, 20]))
        self.assertIsNone(complete_mean([10, None, 30]))
        self.assertEqual(complete_mean([10, 20, 30]), 20)

    def test_verified_necessary_failure_can_close_not_promote(self) -> None:
        full, partial, name = self.fixture()
        result = classify(full, partial, name)
        self.assertTrue(result['bounded_candidate_closed'])
        self.assertFalse(result['full_batch_engineering_passed'])
        self.assertFalse(result['confirmation_authorized'])

    def test_unexpected_arithmetic_error_blocks_conclusion(self) -> None:
        full, partial, name = self.fixture()
        full['checks']['raw_metric'] = False
        self.assertFalse(classify(full, partial, name)['bounded_candidate_closed'])

    def test_partial_audit_failure_blocks_conclusion(self) -> None:
        full, partial, name = self.fixture()
        partial['passed'] = False
        self.assertFalse(classify(full, partial, name)['bounded_candidate_closed'])

    def test_no_observed_method_failure_not_called_closed(self) -> None:
        full, partial, name = self.fixture()
        full['safety_qualified'] = {key: True for key in full['safety_qualified']}
        self.assertFalse(classify(full, partial, name)['bounded_candidate_closed'])


if __name__ == '__main__':
    unittest.main()
