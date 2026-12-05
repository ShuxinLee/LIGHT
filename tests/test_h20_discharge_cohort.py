import unittest
from utils.behavior.discharge_cohort import DischargeCohort


class CohortTests(unittest.TestCase):
    def make(self):
        return DischargeCohort(0., 'in', {'a': {}, 'b': {}}, {})

    def test_identity_not_arrivals(self):
        c = self.make()
        c.step(0, .5, {'a': ':j', 'b': 'in', 'new': ':j'}, {':j'}, True, set())
        self.assertEqual(c.record()['count'], 1)
        c.step(.5, 1, {'a': ':j', 'b': ':j'}, {':j'}, True, set())
        self.assertEqual(c.record()['fixed_horizon_count'], 2)

    def test_phase_censor_precedes_crossing(self):
        c = self.make()
        c.step(0, .5, {'a': ':j', 'b': ':j'}, {':j'}, False, set())
        self.assertEqual(c.record()['count'], 0)
        self.assertIsNone(c.record()['fixed_horizon_count'])

    def test_physical_censor(self):
        c = self.make()
        c.step(0, .5, {'a': ':j', 'b': ':j'}, {':j'}, True, {'a'})
        self.assertEqual(c.record()['censors']['a'], 'PHYSICAL_CENSOR')
        self.assertFalse(c.record()['eligible_fixed_horizon'])

    def test_full_horizon_unresolved_count_valid(self):
        c = self.make()
        for i in range(20):
            c.step(i / 2, (i+1) / 2, {'a': ':j', 'b': 'in'}, {':j'}, True, set())
        self.assertEqual(c.record()['fixed_horizon_count'], 1)

    def test_lane_change_not_zero_label(self):
        c = self.make()
        c.step(0, .5, {'a': 'other', 'b': 'in'}, {':j'}, True, set())
        c.close(.5)
        self.assertIsNone(c.record()['fixed_horizon_count'])

    def test_empty_excluded(self):
        self.assertFalse(DischargeCohort(0, 'in', {}, {}).record()['eligible_fixed_horizon'])

    def test_end_not_complete(self):
        c = self.make()
        c.close(0.)
        self.assertIsNone(c.record()['fixed_horizon_count'])

    def test_gap_rejected(self):
        with self.assertRaises(ValueError):
            self.make().step(1., 1.5, {}, {':j'}, True, set())

    def test_unobserved_end_rejected(self):
        with self.assertRaises(ValueError):
            self.make().close(2.)

if __name__ == '__main__':
    unittest.main()
