import unittest
from scripts.verify_h30_identity_failure_v1 import first_difference, reconstruct


class ClosureFixtures(unittest.TestCase):
    def test_identical_reference(self) -> None:
        self.assertIsNone(first_difference({'speed':1.}, {'speed':1.}))

    def test_numeric_drift_not_safety_success(self) -> None:
        self.assertIsNotNone(first_difference({'acceleration':1.}, {'acceleration':1.01}))

    def test_counts_exact(self) -> None:
        self.assertIsNotNone(first_difference({'n':1}, {'n':2}))

    def test_clock_exact(self) -> None:
        self.assertIsNotNone(first_difference({'time':1.}, {'time':1.+1e-9}))

    def test_nonfinite_fails(self) -> None:
        self.assertIsNotNone(first_difference(float('nan'),float('nan')))

    def test_reconstruction_node_sum_and_original_reward(self) -> None:
        raw={'lanes':{'a':{'speeds':[0.,10.],'limit':10.,'halting':1}},
             'nodes':{'n':{'roads':[['a']],'queue':1,'delay':.5}},
             'reward_raw':[{'incoming_detector_queue':[[2]],'incoming_counts':[2],
                            'outgoing_counts':[0],'actual_reward':-3.}], 'queue':1.,'delay':.5}
        self.assertEqual(reconstruct(raw),(1.,.5,[-3.],0.))

    def test_changed_metric_is_detected(self) -> None:
        raw={'lanes':{'a':{'speeds':[0.],'limit':10.,'halting':1}},
             'nodes':{'n':{'roads':[['a']],'queue':0,'delay':0.}},
             'reward_raw':[{'incoming_detector_queue':[[0]],'incoming_counts':[0],
                            'outgoing_counts':[0],'actual_reward':0.}], 'queue':0.,'delay':0.}
        self.assertGreater(reconstruct(raw)[-1],0.)


if __name__=='__main__':
    unittest.main()
