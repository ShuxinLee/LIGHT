from __future__ import annotations

import unittest

from scripts.audit_b22_safety_congestion import nonempty_array


class B22SafetyCongestionTests(unittest.TestCase):
    def test_empty_array(self) -> None:
        self.assertFalse(nonempty_array('{"departed_ids": []}', "departed_ids"))

    def test_nonempty_array(self) -> None:
        self.assertTrue(nonempty_array('{"departed_ids": ["1"]}', "departed_ids"))

    def test_missing_array(self) -> None:
        self.assertFalse(nonempty_array('{"other": ["1"]}', "departed_ids"))


if __name__ == "__main__":
    unittest.main()
