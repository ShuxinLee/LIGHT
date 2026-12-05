import unittest
from tests.test_h20_startup import lane
from utils.behavior.exact_startup import ExactStartupTracker


class ExactTests(unittest.TestCase):
    def test_initial_green_excluded(self):
        t = ExactStartupTracker()
        self.assertEqual(t.applied(1., {'in': lane(True)}, {'in': lane(True)}), [])
        self.assertFalse(t.pending)

    def test_exact_onset_and_causal_features(self):
        t = ExactStartupTracker()
        old = lane(False)
        t.applied(1., {'in': old}, {'in': lane(True)})
        old['features'][0] = 99
        t.observe(1., 1.5, {'in': lane(True)}, {'in': lane(True)}, {'v': 'in'}, set())
        row = t.observe(1.5, 2., {'in': lane(True)}, {'in': lane(True)}, {'v': ':j'}, set())[0]
        self.assertEqual(row['latency_interval'], [.5, 1.])
        self.assertEqual(row['pre_onset_features'], [1., 0.])
        self.assertEqual(row['vehicle'], 'v')

    def test_empty(self):
        row = ExactStartupTracker().applied(1., {'in': lane(False, None)}, {'in': lane(True)})[0]
        self.assertIsNone(row['latency_interval'])

    def test_physical_censor(self):
        t = ExactStartupTracker()
        t.applied(1., {'in': lane(False)}, {'in': lane(True)})
        row = t.observe(1., 1.5, {'in': lane(True)}, {'in': lane(True)}, {'v': ':j'}, {'v'})[0]
        self.assertFalse(row['event'])

    def test_phase_censor(self):
        t = ExactStartupTracker()
        t.applied(1., {'in': lane(False)}, {'in': lane(True)})
        row = t.observe(1., 1.5, {'in': lane(False)}, {'in': lane(False)}, {'v': 'in'}, set())[0]
        self.assertEqual(row['termination'], 'PHASE_CHANGE_CENSOR')

if __name__ == '__main__':
    unittest.main()
