import unittest

from scripts.audit_b27_incremental_service_over_history import action_design


class B27IncrementalDesignTests(unittest.TestCase):
    def setUp(self):
        phase = {"queue": 1, "count": 2, "mean_speed": 3, "downstream_count": 4}
        self.record = {
            "phase_traffic": [dict(phase) for _ in range(4)],
            "current_phase": 1,
            "history": {
                "available_fraction": 1,
                "sample_count": 2,
                "span": 3,
                "accel_mean": -0.2,
                "accel_std": 0.5,
                "deceleration_share": 0.25,
            },
        }

    def test_equal_dimension_and_common_history(self):
        control = action_design(self.record, 2, None)
        candidate = action_design(self.record, 2, [0.1] * 6)
        self.assertEqual(len(control), 132)
        self.assertEqual(len(candidate), 132)
        active_start = 2 * 33
        self.assertEqual(control[active_start:active_start + 27], candidate[active_start:active_start + 27])
        self.assertEqual(control[active_start + 27:active_start + 33], [0.0] * 6)

    def test_action_blocks_are_disjoint(self):
        design = action_design(self.record, 3, [0.2] * 6)
        self.assertTrue(all(value == 0 for value in design[:99]))
        self.assertTrue(any(value != 0 for value in design[99:]))


if __name__ == "__main__":
    unittest.main()
