import unittest
from scripts.run_h21_realized_prediction import eligible_time


class TimeScopeTests(unittest.TestCase):
    def test_scope(self) -> None:
        for t in (20.5, 21.5, 28.5, 598.5):
            self.assertTrue(eligible_time(t))
        for t in (0., .5, 19.5, 29.5, 30., 599.5, 600.):
            self.assertFalse(eligible_time(t))


if __name__ == '__main__':
    unittest.main()
