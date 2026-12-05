import unittest
from scripts.audit_h21_transitions import classify


class TransitionTests(unittest.TestCase):
    def test_categories(self) -> None:
        edges = {'in0': 'in', 'in1': 'in', 'out0': 'out', 'other': 'else'}
        links = {'in0': {('J', 0, 'out0', ':via')}}
        for destination, category in ((None, 'disappeared'), ('in0', 'stayed'),
                                      ('in1', 'same_edge_lane_change'), ('out0', 'confirmed'),
                                      (':via', 'confirmed'), ('other', 'unresolved')):
            self.assertEqual(classify('in0', destination, edges, links)[0], category)

    def test_ambiguity_not_discharge(self) -> None:
        links = {'in': {('J', 0, 'out', ':a'), ('J', 1, 'out', ':b')}}
        self.assertEqual(classify('in', 'out', {}, links), ('ambiguous', None))


if __name__ == '__main__':
    unittest.main()
