import unittest
from utils.behavior.discharge_duration import duration_label

class DurationTests(unittest.TestCase):
    def row(self):
        return dict(onset=1., cohort={'a':{}, 'b':{}}, censors={}, unresolved=[],
                    crossings={'a':[1.5,2.], 'b':[3.,3.5]}, observed_until=3.5,
                    termination='ALL_RESOLVED')
    def test_complete(self):
        r = duration_label(self.row())
        self.assertEqual((r['lower'],r['upper']), (2.,2.5))
    def test_phase(self):
        r = self.row(); r.update(censors={'b':'PHASE_CENSOR'}, crossings={'a':[1.5,2.]})
        self.assertEqual(duration_label(r)['lower'], 2.5)
        self.assertFalse(duration_label(r)['event'])
    def test_mixed_rejected(self):
        r = self.row(); r['censors']={'b':'LANE_CHANGE_CENSOR'}
        self.assertEqual(duration_label(r)['status'], 'UNAVAILABLE_EARLIEST_CENSOR_TIME')
    def test_horizon(self):
        r = self.row(); r.update(crossings={}, unresolved=['a','b'], termination='HORIZON', observed_until=11.)
        self.assertEqual(duration_label(r)['lower'],10.)
    def test_zero(self):
        r = self.row(); r.update(crossings={}, unresolved=['a','b'], termination='TRAJECTORY_END', observed_until=1.)
        self.assertEqual(duration_label(r)['status'],'ZERO_EXPOSURE')

if __name__ == '__main__':
    unittest.main()
