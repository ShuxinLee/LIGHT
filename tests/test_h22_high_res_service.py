from __future__ import annotations

import unittest

from scripts.audit_h22_high_res_service import (
    has_observation,
    reduction,
    signal_episodes,
    yellow_durations,
)
from scripts.run_h22_high_res_service_trace import transition_candidates


class H22HighResolutionServiceTest(unittest.TestCase):
    def test_signal_episode_tracks_exact_onset(self) -> None:
        rows = [
            {"time": 0.0, "states": {"J": "r"}},
            {"time": 0.1, "states": {"J": "G"}},
            {"time": 0.2, "states": {"J": "G"}},
            {"time": 0.3, "states": {"J": "y"}},
        ]
        episodes = signal_episodes(rows)
        self.assertEqual(episodes[(0.2, "J", 0)], 0.1)
        self.assertIsNone(episodes[(0.3, "J", 0)])

    def test_queue_window_is_causal_and_closed(self) -> None:
        self.assertTrue(has_observation([4.9, 5.0], 5.0, 10.0))
        self.assertFalse(has_observation([10.1], 5.0, 10.0))

    def test_transition_requires_unique_connected_lane(self) -> None:
        links = [("J", 0, "out", "via"), ("J", 1, "other", "")]
        self.assertEqual(len(transition_candidates(links, "via")), 1)
        self.assertEqual(transition_candidates(links, "unknown"), [])

    def test_yellow_duration_uses_registered_tick(self) -> None:
        rows = []
        for index in range(35):
            state = "y" if index < 30 else "G"
            rows.append({"time": index / 10, "states": {"J": state}})
        self.assertAlmostEqual(yellow_durations(rows)[0], 3.0)

    def test_reduction_direction(self) -> None:
        self.assertAlmostEqual(reduction(4.0, 3.0), 0.25)


if __name__ == "__main__":
    unittest.main()
