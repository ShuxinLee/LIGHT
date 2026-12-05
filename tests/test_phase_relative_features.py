import unittest
from utils.behavior.phase_relative_features import phase_contrast,phase_vector


class PhaseTests(unittest.TestCase):
    def test_zero_and_matched_inputs(self):
        t = [dict(queue=2,count=3,mean_speed=4,downstream_count=5)]*4
        h = [dict(sample_count=10,acceleration_mean=float(i)) for i in range(4)]
        self.assertEqual(phase_contrast(t,h,1,1,True),[0.]*7)
        a,b = phase_contrast(t,h,1,0,False),phase_contrast(t,h,1,0,True)
        self.assertEqual(a[:6],b[:6])
        self.assertEqual(b[-1],1.)

    def test_missing_and_invalid(self):
        t=dict(queue=0,count=0,mean_speed=0,downstream_count=0)
        self.assertEqual(phase_vector(t,dict(sample_count=0,acceleration_mean=None),True),[0.]*7)
        with self.assertRaises(ValueError):
            phase_vector(t,dict(sample_count=1,acceleration_mean=None),False)


if __name__=='__main__':unittest.main()
