import unittest
import numpy as np
from scripts.fit_h20_anchored_cv import contrast


class ContrastTests(unittest.TestCase):
    def test_zero_and_antisymmetry(self) -> None:
        r = dict(decision_time=300, traffic_timestamp=300, history_timestamp=300,
            current_phase=1, phase_traffic=[dict(queue=1,count=2,mean_speed=3,downstream_count=4)]*4,
            history=dict(available_fraction=1,sample_count=10,span=5,accel_mean=.2,accel_std=.1,deceleration_share=.3))
        for history in (True, False):
            for a in range(4):
                np.testing.assert_array_equal(contrast(r,a,a,history), np.zeros(120))
                np.testing.assert_array_equal(contrast(r,a,1,history), -contrast(r,1,a,history))


if __name__ == '__main__':
    unittest.main()
