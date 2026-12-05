from __future__ import annotations

import unittest

from scripts.audit_h21_service_event_availability import (
    green_onset,
    has_queued_observation,
    is_green,
    reduction_percent,
)


class H21ServiceEventAvailabilityTest(unittest.TestCase):
    def test_green_onset_tracks_contiguous_run(self) -> None:
        signals = {
            0.5: {"J": "r"},
            1.0: {"J": "G"},
            1.5: {"J": "G"},
            2.0: {"J": "G"},
        }
        self.assertEqual(green_onset(signals, 2.0, "J", 0), 1.0)
        self.assertIsNone(green_onset(signals, 0.5, "J", 0))

    def test_queued_observation_window_is_causal_and_closed(self) -> None:
        observations = [4.5, 5.0, 7.0]
        self.assertTrue(has_queued_observation(observations, 5.0, 6.0))
        self.assertFalse(has_queued_observation(observations, 5.1, 6.9))

    def test_green_link_index_is_checked(self) -> None:
        self.assertTrue(is_green("rGr", 1))
        self.assertFalse(is_green("rGr", 0))
        self.assertFalse(is_green("rGr", 4))

    def test_reduction_direction(self) -> None:
        self.assertAlmostEqual(reduction_percent(2.0, 1.8), 10.0)
        self.assertAlmostEqual(reduction_percent(2.0, 2.2), -10.0)


if __name__ == "__main__":
    unittest.main()
