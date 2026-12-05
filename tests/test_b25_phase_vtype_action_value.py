import unittest

import numpy as np

from scripts.audit_b25_phase_vtype_action_value import action_design, fit_ridge


class B25ActionValueTests(unittest.TestCase):
    def record(self):
        return {
            "current_phase": 2,
            "phase_traffic": [
                {"queue": action + 1, "count": action + 2, "mean_speed": 3.0, "downstream_count": 4}
                for action in range(4)
            ],
            "history": {"available_fraction": 1.0, "sample_count": 20, "span": 10.0},
        }

    def test_equal_design_dimension_and_action_blocks(self):
        traffic = action_design(self.record(), 1, None)
        behavior = action_design(self.record(), 1, [0.1, 0.2, 0.3, 1.0])
        self.assertEqual(len(traffic), 120)
        self.assertEqual(len(behavior), 120)
        self.assertEqual(sum(value != 0 for value in traffic[:30]), 0)
        self.assertGreater(sum(value != 0 for value in behavior[30:60]), 0)
        self.assertEqual(sum(value != 0 for value in behavior[60:]), 0)

    def test_behavior_slots_can_change_action_ranking(self):
        rows = []
        targets = []
        for action in range(4):
            for behavior_value in (0.0, 1.0):
                rows.append(action_design(self.record(), action, [behavior_value, 0.0, 0.0, 1.0]))
                targets.append((action - 2 * behavior_value) ** 2)
        x = np.asarray(rows, dtype=float)
        scale, weights = fit_ridge(x, np.asarray(targets, dtype=float))
        predictions = x / scale @ weights
        self.assertTrue(np.all(np.isfinite(predictions)))
        self.assertNotEqual(int(np.argmin(predictions[:4])), int(np.argmin(predictions[4:])))


if __name__ == "__main__":
    unittest.main()
