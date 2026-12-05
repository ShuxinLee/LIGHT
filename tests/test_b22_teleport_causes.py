from __future__ import annotations

import unittest

from scripts.analyze_b22_teleport_causes import LANE_PATTERN, REASON_PATTERN


class B22TeleportCauseTests(unittest.TestCase):
    def test_reason_and_lane(self) -> None:
        text = "waited too long (yield), lane='-E28_2', time=616.50."
        self.assertEqual(REASON_PATTERN.search(text).group(1), "yield")
        self.assertEqual(LANE_PATTERN.search(text).group(1), "-E28_2")


if __name__ == "__main__":
    unittest.main()
