from __future__ import annotations

import unittest
import numpy as np

from utils.traffic.h29_common_interval import NativeIntervalRewards


class TemporalRewardTests(unittest.TestCase):
    def test_native_stack_mean_and_not_endpoint(self):
        raw = [np.arange(16, dtype=np.float64) - tick for tick in range(20)]
        accumulator = NativeIntervalRewards()
        for reward in raw:
            accumulator.add(reward)
        np.testing.assert_array_equal(accumulator.mean(), np.mean(np.stack(raw), axis=0))
        self.assertFalse(np.array_equal(accumulator.mean(), raw[-1]))

    def test_copies_inputs(self):
        accumulator = NativeIntervalRewards(1, 1)
        value = np.array([-5.])
        accumulator.add(value)
        value[0] = 100
        self.assertEqual(accumulator.mean()[0], -5)

    def test_incomplete_or_excess_interval_rejected(self):
        accumulator = NativeIntervalRewards(1, 1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            accumulator.mean()
        accumulator.add([-1])
        with self.assertRaisesRegex(ValueError, "too many"):
            accumulator.add([-1])

    def test_shape_and_finiteness(self):
        for value in ([-1], [[-1, -1]], [float('nan'), 0], [float('inf'), 0]):
            with self.assertRaisesRegex(ValueError, "scalar"):
                NativeIntervalRewards(2, 1).add(value)


if __name__ == '__main__':
    unittest.main()
