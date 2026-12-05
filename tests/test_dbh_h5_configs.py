import unittest
from pathlib import Path

from common.utils import load_config


ROOT = Path(__file__).resolve().parents[1]


class DBHH5ConfigTest(unittest.TestCase):
    CONFIGS = {
        "exp_redesign_h5_ppo_lc": (50, False, "exp_redesign_h5_ppo_lc"),
        "exp_redesign_h5_dbh_lc_film": (50, True, "exp_redesign_h5_dbh_lc_film"),
        "smoke_redesign_h5_ppo_lc": (1, False, "smoke_redesign_h5_ppo_lc"),
        "smoke_redesign_h5_dbh_lc_film": (1, True, "smoke_redesign_h5_dbh_lc_film"),
        "confirm_redesign_h5_ppo_lc": (200, False, "confirm_redesign_h5_ppo_lc"),
        "confirm_redesign_h5_dbh_lc_film": (
            200,
            True,
            "confirm_redesign_h5_dbh_lc_film",
        ),
    }

    def test_frozen_boundaries_and_training_budgets(self) -> None:
        for config_name, (episodes, behavior_state, model_name) in self.CONFIGS.items():
            with self.subTest(config=config_name):
                config, _, duplicate_errors = load_config(
                    str(ROOT / "configs" / "tsc" / f"{config_name}.yml")
                )
                self.assertEqual(duplicate_errors, [])
                world = config["world"]
                model = config["model"]
                trainer = config["trainer"]
                self.assertTrue(world["only_signal_control"])
                self.assertTrue(world["disable_route_guidance"])
                self.assertTrue(world["disable_reroute"])
                self.assertTrue(world["disable_dynamic_assignment"])
                self.assertFalse(world["behavior_reward"]["enabled"])
                self.assertEqual(world["behavior_state"]["enabled"], behavior_state)
                self.assertEqual(model["name"], model_name)
                self.assertEqual(model["device"], "cuda")
                self.assertEqual(trainer["episodes"], episodes)
                self.assertEqual(trainer["steps"], 300 if episodes == 1 else 3600)
                self.assertEqual(trainer["test_steps"], 300 if episodes == 1 else 3600)

    def test_job_matrix_uses_frozen_unseen_seeds(self) -> None:
        from scripts.run_dbh_h5_jobs import build_jobs

        jobs, _ = build_jobs(ROOT, "screen")
        self.assertEqual(len(jobs), 6)
        self.assertEqual({int(job["seed"]) for job in jobs}, {71, 72, 73})
        self.assertEqual({job["method"] for job in jobs}, {"PPO-LC", "DBH-LC-FiLM-PPO"})

    def test_confirmation_matrix_uses_independent_frozen_seeds(self) -> None:
        from scripts.run_dbh_h5_jobs import build_jobs

        jobs, summary_dir = build_jobs(ROOT, "confirm")
        self.assertEqual(len(jobs), 6)
        self.assertEqual({int(job["seed"]) for job in jobs}, {81, 82, 83})
        self.assertTrue(all(int(job["episodes"]) == 200 for job in jobs))
        self.assertEqual(summary_dir.name, "dbh_redesign_h5_confirmation_200ep")


if __name__ == "__main__":
    unittest.main()
