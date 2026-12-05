import unittest
from argparse import Namespace
from pathlib import Path

from utils.logger import build_config


class BCGPPOConfigTest(unittest.TestCase):
    def test_all_bcg_50ep_configs_exist(self):
        root = Path(__file__).resolve().parents[1]
        for idx in range(1, 10):
            matches = list((root / "configs" / "tsc").glob(f"exp_bcg_{idx:02d}_*.yml"))
            self.assertGreaterEqual(len(matches), 1)
        for name in (
            "exp_bcg_07_bcg_ppo_random_behavior.yml",
            "exp_bcg_08_bcg_ppo_time_shift_behavior.yml",
            "exp_bcg_09_bcg_ppo_space_shuffle_behavior.yml",
        ):
            self.assertTrue((root / "configs" / "tsc" / name).exists(), name)

    def test_bcg_configs_keep_signal_control_only(self):
        for agent_name in ("exp_bcg_01_ppo_base", "exp_bcg_06_bcg_ppo_full"):
            args = Namespace(
                task="tsc",
                agent=agent_name,
                world="sumo",
                network="changsha4x4",
                prefix="",
                seed=None,
                debug=True,
                interface="libsumo",
                delay_type="apx",
                thread_num=1,
                ngpu="0",
                dataset="onfly",
            )
            config, _ = build_config(args)

            self.assertTrue(config["world"]["only_signal_control"])
            self.assertTrue(config["world"]["disable_route_guidance"])
            self.assertFalse(config["world"]["behavior_reward"]["enabled"])
            self.assertEqual(config["trainer"]["episodes"], 50)
            self.assertEqual(config["trainer"]["steps"], 3600)


if __name__ == "__main__":
    unittest.main()
