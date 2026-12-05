import copy
import unittest
from utils.behavior.action_value_features import build_features

class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.r=dict(decision_time=300,traffic_timestamp=300,history_timestamp=299.5,
          current_phase=0,phase_traffic=[dict(queue=1,count=2,mean_speed=3,downstream_count=1) for _ in range(4)],
          history=dict(available_fraction=.5,sample_count=10,span=5,accel_mean=.1,accel_std=.2,deceleration_share=.3))

    def test_matched_schema(self):
        a=build_features(self.r,1,False); b=build_features(self.r,1,True)
        self.assertEqual(len(a),33)
        self.assertEqual(a[:27],b[:27])
        self.assertEqual(a[-6:],[0.]*6)

    def test_future_rejected(self):
        for key in ('traffic_timestamp','history_timestamp'):
            r=copy.deepcopy(self.r);r[key]=301
            with self.assertRaises(ValueError):build_features(r,0,True)

    def test_nonfinite_rejected(self):
        self.r['history']['accel_mean']=float('nan')
        with self.assertRaises(ValueError):build_features(self.r,0,False)

    def test_action_rejected(self):
        with self.assertRaises(ValueError):build_features(self.r,4,True)

if __name__=='__main__':unittest.main()
