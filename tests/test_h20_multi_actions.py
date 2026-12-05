import unittest
from scripts.run_h20_multi_actions import expected_action, yellow_check

class MultiActionTests(unittest.TestCase):
    def test_boundaries(self):
        a=[0,1,2,3]
        for step in (0,599,620,1199):
            self.assertEqual(expected_action(a,2,4,step,2),a)
        for step in (600,619):
            self.assertEqual(expected_action(a,2,4,step,2),[0,1,3,3])
        self.assertEqual(a,[0,1,2,3])

    def test_yellow_duration(self):
        def rows(n):
            return [dict(state=dict(signals={'a':{'state':s}})) for s in ['G']+['y']*n+['r']]
        self.assertTrue(yellow_check(rows(6)))
        self.assertFalse(yellow_check(rows(5)))

if __name__=='__main__':
    unittest.main()
