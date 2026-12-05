import unittest
from pathlib import Path

from common.utils import load_config


ROOT = Path(__file__).resolve().parents[1]


class DBHRedesignV2ConfigTest(unittest.TestCase):
    CONFIGS = {
        "exp_redesign_01_ppo_lc": (50, False, "exp_redesign_01_ppo_lc"),
        "exp_redesign_02_ppo_ats_v2": (50, False, "exp_redesign_02_ppo_ats_v2"),
        "exp_redesign_03_dbh_film_ppo_v2": (50, True, "exp_redesign_03_dbh_film_ppo_v2"),
        "exp_redesign_04_dbh_experts_ppo_v2": (
            50,
            True,
            "exp_redesign_04_dbh_experts_ppo_v2",
        ),
        "smoke_redesign_01_ppo_lc": (1, False, "smoke_redesign_01_ppo_lc"),
        "smoke_redesign_02_ppo_ats_v2": (1, False, "smoke_redesign_02_ppo_ats_v2"),
        "smoke_redesign_03_dbh_film_ppo_v2": (
            1,
            True,
            "smoke_redesign_03_dbh_film_ppo_v2",
        ),
        "smoke_redesign_04_dbh_experts_ppo_v2": (
            1,
            True,
            "smoke_redesign_04_dbh_experts_ppo_v2",
        ),
    }

    def test_final_merged_configs_preserve_experiment_boundaries(self) -> None:
        for config_name, (episodes, behavior_state, model_name) in self.CONFIGS.items():
            with self.subTest(config=config_name):
                path = ROOT / "configs" / "tsc" / f"{config_name}.yml"
                config, _, duplicate_errors = load_config(str(path))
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
                self.assertEqual(world["network"], "changsha4x4")
                self.assertEqual(model["name"], model_name)
                self.assertEqual(model["device"], "cuda")
                self.assertEqual(trainer["episodes"], episodes)
                self.assertEqual(trainer["steps"], 300 if episodes == 1 else 3600)
                self.assertEqual(trainer["test_steps"], 300 if episodes == 1 else 3600)

    def test_screening_configs_do_not_reuse_smoke_model_names(self) -> None:
        for config_name in self.CONFIGS:
            path = ROOT / "configs" / "tsc" / f"{config_name}.yml"
            config, _, _ = load_config(str(path))
            if config_name.startswith("exp_"):
                self.assertFalse(config["model"]["name"].startswith("smoke_"))


if __name__ == "__main__":
    unittest.main()
