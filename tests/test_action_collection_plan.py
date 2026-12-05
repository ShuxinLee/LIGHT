import unittest
from utils.behavior.action_collection_plan import MODES, RANKS, decode_mode
from scripts.run_h20_multi_actions import expected_action


class PlanTests(unittest.TestCase):
    def test_exhaustive(self) -> None:
        self.assertEqual(len(set(MODES)), 13)
        for rank in RANKS:
            for baseline in range(4):
                choices = {(baseline + decode_mode(m)[1]) % 4 for m in MODES[1:]
                           if decode_mode(m)[0] == rank}
                self.assertEqual(choices, set(range(4)) - {baseline})

    def test_local_window(self) -> None:
        a = [2]*16
        for offset in (1, 2, 3):
            for t in (599, 600, 619, 620):
                result = expected_action(a, 5, 4, t, 2, offset)
                self.assertEqual(result[:5]+result[6:], a[:5]+a[6:])
                self.assertEqual(result[5], (2+offset)%4 if 600 <= t < 620 else 2)
                self.assertEqual(a, [2]*16)

    def test_invalid(self) -> None:
        for mode in ('rank1_1', 'rank5_0', 'rank5_4', 'rank5_1_2', 'x'):
            with self.assertRaises(ValueError):
                decode_mode(mode)


if __name__ == '__main__':
    unittest.main()
