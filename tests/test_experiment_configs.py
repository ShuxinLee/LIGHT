import os
import unittest
from pathlib import Path

from utils.logger import load_config


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = ROOT / "configs" / "experiments_behavior_signal"
TSC_DIR = ROOT / "configs" / "tsc"


EXPERIMENTS = {
    "1_fixedtime_signal_only": {
        "file": "1_fixedtime_signal_only.yml",
        "agent": "exp_1_fixedtime_signal_only",
        "model": "fixedtime",
        "behavior_state": False,
        "behavior_reward": False,
    },
    "2_maxpressure_signal_only": {
        "file": "2_maxpressure_signal_only.yml",
        "agent": "exp_2_maxpressure_signal_only",
        "model": "maxpressure",
        "behavior_state": False,
        "behavior_reward": False,
    },
    "3_dqn_signal_only": {
        "file": "3_dqn_signal_only.yml",
        "agent": "exp_3_dqn_signal_only",
        "model": "dqn",
        "behavior_state": False,
        "behavior_reward": False,
    },
    "4_dqn_behavior_state": {
        "file": "4_dqn_behavior_state.yml",
        "agent": "exp_4_dqn_behavior_state",
        "model": "dqn",
        "behavior_state": True,
        "behavior_reward": False,
    },
    "5_dqn_behavior_state_reward": {
        "file": "5_dqn_behavior_state_reward.yml",
        "agent": "exp_5_dqn_behavior_state_reward",
        "model": "dqn",
        "behavior_state": True,
        "behavior_reward": True,
    },
    "6_bha_ddqn_full": {
        "file": "6_bha_ddqn_full.yml",
        "agent": "exp_6_bha_ddqn_full",
        "model": "bha_ddqn",
        "behavior_state": True,
        "behavior_reward": True,
    },
}


def load_experiment_config(name):
    return load_config(str(EXPERIMENT_DIR / EXPERIMENTS[name]["file"]))[0]


def contains_forced_libsumo(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "interface" and item == "libsumo":
                return True
            if contains_forced_libsumo(item):
                return True
    if isinstance(value, list):
        return any(contains_forced_libsumo(item) for item in value)
    return False


class ExperimentConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.chdir(ROOT)

    def test_six_experiment_configs_exist(self):
        for meta in EXPERIMENTS.values():
            self.assertTrue((EXPERIMENT_DIR / meta["file"]).exists())

    def test_tsc_wrapper_configs_exist(self):
        for meta in EXPERIMENTS.values():
            self.assertTrue((TSC_DIR / f"{meta['agent']}.yml").exists())

    def test_all_configs_keep_only_signal_control(self):
        for name in EXPERIMENTS:
            config = load_experiment_config(name)
            world = config["world"]
            self.assertTrue(world["only_signal_control"], name)
            self.assertTrue(world["disable_route_guidance"], name)
            self.assertTrue(world["disable_emv_injection"], name)
            self.assertTrue(world["disable_emv_preemption"], name)

    def test_baseline_configs_disable_behavior_state_and_reward(self):
        for name in ("1_fixedtime_signal_only", "2_maxpressure_signal_only", "3_dqn_signal_only"):
            world = load_experiment_config(name)["world"]
            self.assertFalse(world["behavior_data"]["enabled"], name)
            self.assertFalse(world["behavior_state"]["enabled"], name)
            self.assertFalse(world["behavior_reward"]["enabled"], name)

    def test_behavior_state_configs_enable_behavior_state(self):
        for name in ("4_dqn_behavior_state", "5_dqn_behavior_state_reward", "6_bha_ddqn_full"):
            world = load_experiment_config(name)["world"]
            self.assertTrue(world["behavior_data"]["enabled"], name)
            self.assertTrue(world["behavior_state"]["enabled"], name)

    def test_behavior_reward_configs_enable_behavior_reward(self):
        for name in ("5_dqn_behavior_state_reward", "6_bha_ddqn_full"):
            world = load_experiment_config(name)["world"]
            self.assertTrue(world["behavior_reward"]["enabled"], name)

    def test_bha_ddqn_config_uses_bha_ddqn_model_name(self):
        config = load_experiment_config("6_bha_ddqn_full")
        self.assertEqual(config["model"]["name"], "bha_ddqn")

    def test_model_names_match_experiment_groups(self):
        for name, meta in EXPERIMENTS.items():
            config = load_experiment_config(name)
            self.assertEqual(config["model"]["name"], meta["model"], name)

    def test_configs_do_not_force_libsumo(self):
        for name in EXPERIMENTS:
            config = load_experiment_config(name)
            self.assertFalse(contains_forced_libsumo(config), name)


if __name__ == "__main__":
    unittest.main()
