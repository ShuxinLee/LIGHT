import csv
import os
import unittest
from pathlib import Path

from scripts.check_behavior_data_ready import MANIFEST_PATH, write_manifest
from utils.logger import load_config


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = ROOT / "configs" / "experiments_behavior_signal"
FORMAL_SCRIPT = ROOT / "scripts" / "run_behavior_signal_formal_experiments.ps1"
CHECK_SCRIPT = ROOT / "scripts" / "check_behavior_data_ready.py"
COLLECT_SCRIPT = ROOT / "scripts" / "collect_behavior_signal_results.py"
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary"

CONFIGS = {
    "1_fixedtime_signal_only": "1_fixedtime_signal_only.yml",
    "2_maxpressure_signal_only": "2_maxpressure_signal_only.yml",
    "3_dqn_signal_only": "3_dqn_signal_only.yml",
    "4_dqn_behavior_state": "4_dqn_behavior_state.yml",
    "5_dqn_behavior_state_reward": "5_dqn_behavior_state_reward.yml",
    "6_bha_ddqn_full": "6_bha_ddqn_full.yml",
}
BEHAVIOR_CONFIGS = {
    "4_dqn_behavior_state",
    "5_dqn_behavior_state_reward",
    "6_bha_ddqn_full",
}


def load_experiment(name):
    return load_config(str(EXPERIMENT_DIR / CONFIGS[name]))[0]


class FormalExperimentFreezeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.chdir(ROOT)
        write_manifest()

    def test_formal_run_script_exists(self):
        self.assertTrue(FORMAL_SCRIPT.exists())

    def test_behavior_data_check_script_exists(self):
        self.assertTrue(CHECK_SCRIPT.exists())

    def test_experiment_manifest_can_be_generated(self):
        self.assertTrue(MANIFEST_PATH.exists())
        with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 18)
        self.assertTrue(all(row["status"] == "PLANNED" for row in rows))

    def test_all_formal_configs_keep_signal_control_only(self):
        for name in CONFIGS:
            world = load_experiment(name)["world"]
            self.assertTrue(world["only_signal_control"], name)
            self.assertTrue(world["disable_route_guidance"], name)
            self.assertTrue(world["disable_emv_injection"], name)
            self.assertTrue(world["disable_emv_preemption"], name)

    def test_behavior_configs_require_behavior_data_paths(self):
        for name in BEHAVIOR_CONFIGS:
            world = load_experiment(name)["world"]
            behavior_data = world["behavior_data"]
            self.assertTrue(behavior_data["enabled"], name)
            self.assertIn("style_distribution_file", behavior_data, name)
            self.assertIn("intersection_mapping_file", behavior_data, name)
            self.assertIn("simulation_start_time", behavior_data, name)

    def test_formal_summary_dir_is_separate_from_small_smoke(self):
        script_text = COLLECT_SCRIPT.read_text(encoding="utf-8")
        formal_text = FORMAL_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("--mode", script_text)
        self.assertIn("behavior_signal_summary", script_text)
        self.assertIn("formal", script_text)
        self.assertIn("outputs\\behavior_signal_formal", formal_text)
        self.assertNotEqual(SUMMARY_DIR / "formal", SUMMARY_DIR)

    def test_formal_script_defaults_to_traci(self):
        text = FORMAL_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('[string]$Interface = "traci"', text)
        self.assertNotIn('[string]$Interface = "libsumo"', text)

    def test_formal_script_uses_libsignal_bha_python(self):
        text = FORMAL_SCRIPT.read_text(encoding="utf-8")
        self.assertIn(r"D:\Anconda\envs\libsignal_bha\python.exe", text)

    def test_formal_configs_do_not_force_libsumo(self):
        for name in CONFIGS:
            config_text = (EXPERIMENT_DIR / CONFIGS[name]).read_text(encoding="utf-8")
            self.assertNotIn("libsumo", config_text.lower(), name)


if __name__ == "__main__":
    unittest.main()
