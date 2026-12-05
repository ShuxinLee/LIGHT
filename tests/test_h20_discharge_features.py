import unittest
from utils.behavior.discharge_features import discharge_features

class FeatureTests(unittest.TestCase):
    def row(self):
        v=dict(position=5.,speed=0.,acceleration=0.,history=[],type_oracle='behavior_calm')
        return dict(onset=2.,cohort={'a':v.copy(),'b':v.copy()},features=dict(
            feature_time=2.,executed_action_id=1,lane_count=2,queue=2,downstream_occupancy={'out':0.}))
    def test_schema(self):
        f=discharge_features(self.row())
        self.assertEqual(len(f['common']),17)
        self.assertEqual(f['oracle'],[1.,0.,0.])
        self.assertEqual(f['history'],[0.,0.,0.])
    def test_future_rejected(self):
        r=self.row(); r['cohort']['a']['history']=[(3.,1.)]
        with self.assertRaises(ValueError): discharge_features(r)
    def test_outcome_not_input(self):
        r=self.row(); before=discharge_features(r)
        r.update(count=99,crossings={'a':[9,10]},observed_until=100)
        self.assertEqual(before,discharge_features(r))
    def test_history(self):
        r=self.row(); r['cohort']['a']['history']=[(1.,-1.),(2.,1.)]
        f=discharge_features(r)
        self.assertEqual(f['history'],[0.,1.,.5])
        self.assertEqual(f['common'][11:13],[.5,1.])

if __name__ == '__main__': unittest.main()
