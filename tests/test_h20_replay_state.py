import unittest
from utils.behavior.replay_state import first_mismatch

class ReplayTests(unittest.TestCase):
    def test_equal(self): self.assertIsNone(first_mismatch({'a':[1.,None]}, {'a':[1.,None]}))
    def test_tolerance(self): self.assertIsNone(first_mismatch(1.,1.+1e-10))
    def test_large_difference(self): self.assertIsNotNone(first_mismatch(1.,1.00001))
    def test_path(self): self.assertEqual(first_mismatch({'route':['a']},{'route':['b']}),'$.route[0]:value')
    def test_missing_vehicle(self): self.assertIsNotNone(first_mismatch({'v':{}},{}))
    def test_nan(self): self.assertIsNotNone(first_mismatch(float('nan'),float('nan')))
    def test_type(self): self.assertIsNotNone(first_mismatch(1,True))

if __name__=='__main__': unittest.main()
