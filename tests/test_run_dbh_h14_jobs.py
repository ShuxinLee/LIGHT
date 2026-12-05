from __future__ import annotations

from pathlib import Path
import unittest

from scripts.run_dbh_h14_jobs import build_jobs


class H14FrozenJobMatrixTests(unittest.TestCase):
    def test_smoke_matrix(self) -> None:
        jobs, _ = build_jobs(Path(".").resolve(), "smoke")
        self.assertEqual(len(jobs), 2)
        self.assertEqual({job["seed"] for job in jobs}, {"271"})
        self.assertEqual({job["episodes"] for job in jobs}, {"1"})
        self.assertEqual({job["steps"] for job in jobs}, {"300"})

    def test_screen_matrix(self) -> None:
        jobs, _ = build_jobs(Path(".").resolve(), "screen")
        self.assertEqual(len(jobs), 6)
        self.assertEqual({job["seed"] for job in jobs}, {"271", "272", "273"})
        self.assertEqual({job["episodes"] for job in jobs}, {"50"})
        self.assertEqual({job["steps"] for job in jobs}, {"3600"})

    def test_confirmation_matrix_and_paths_are_unique(self) -> None:
        jobs, _ = build_jobs(Path(".").resolve(), "confirm")
        self.assertEqual(len(jobs), 6)
        self.assertEqual({job["seed"] for job in jobs}, {"281", "282", "283"})
        self.assertEqual({job["episodes"] for job in jobs}, {"200"})
        for field in ("run_name", "prefix", "output_dir", "log_path"):
            values = [job[field] for job in jobs]
            self.assertEqual(len(values), len(set(values)))


if __name__ == "__main__":
    unittest.main()
