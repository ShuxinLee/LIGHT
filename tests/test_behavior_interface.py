import math
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from utils.behavior.behavior_loader import BehaviorLoader
from utils.behavior.behavior_provider import BehaviorProvider, DEFAULT_BEHAVIOR
from utils.behavior.intersection_mapping import IntersectionGridMapping
from utils.logger import build_config


class BehaviorInterfaceTest(unittest.TestCase):
    def _write_behavior_csv(self, directory: Path) -> Path:
        behavior_file = directory / "grid_time_style_distribution_wide.csv"
        behavior_file.write_text(
            "\n".join(
                [
                    "grid_x,grid_y,time_bin,total_trip_count,Calm,Neutral,Aggressive",
                    "1,2,2024-01-01 00:00:00,10,2,3,5",
                    "1,2,2024-01-01 00:00:00,10,4,4,2",
                    "1,2,2024-01-01 00:15:00,,6,3,1",
                ]
            ),
            encoding="utf-8",
        )
        return behavior_file

    def _write_mapping_csv(self, directory: Path) -> Path:
        mapping_file = directory / "intersection_grid_mapping.csv"
        mapping_file.write_text(
            "\n".join(["intersection_id,grid_x,grid_y", "J1,1,2"]),
            encoding="utf-8",
        )
        return mapping_file

    def test_loader_reads_counts_and_standardizes_distribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            behavior_file = self._write_behavior_csv(Path(tmp))

            data = BehaviorLoader(str(behavior_file)).load()
            row = data[data["time_bin"].astype(str) == "2024-01-01 00:00:00"].iloc[0]

            self.assertEqual(
                list(data.columns),
                [
                    "grid_x",
                    "grid_y",
                    "time_bin",
                    "total_trip_count",
                    "calm_share",
                    "neutral_share",
                    "aggressive_share",
                    "behavior_entropy",
                    "dominant_style",
                ],
            )
            self.assertEqual(int(row["total_trip_count"]), 20)
            self.assertAlmostEqual(float(row["calm_share"]), 0.3)
            self.assertAlmostEqual(float(row["neutral_share"]), 0.35)
            self.assertAlmostEqual(float(row["aggressive_share"]), 0.35)
            expected_entropy = -sum(
                value * math.log(value + 1e-12) for value in (0.3, 0.35, 0.35)
            )
            self.assertAlmostEqual(float(row["behavior_entropy"]), expected_entropy)
            self.assertEqual(row["dominant_style"], "neutral")

    def test_loader_accepts_share_columns_with_case_variation(self):
        with tempfile.TemporaryDirectory() as tmp:
            behavior_file = Path(tmp) / "grid_time_style_distribution_wide.csv"
            behavior_file.write_text(
                "\n".join(
                    [
                        "grid_x,grid_y,time_bin,total_trip_count,Calm_share,Neutral_share,Aggressive_share",
                        "1,2,2024-01-01 00:00:00,10,0.2,0.5,0.3",
                    ]
                ),
                encoding="utf-8",
            )

            row = BehaviorLoader(str(behavior_file)).load().iloc[0]

            self.assertAlmostEqual(float(row["calm_share"]), 0.2)
            self.assertAlmostEqual(float(row["neutral_share"]), 0.5)
            self.assertAlmostEqual(float(row["aggressive_share"]), 0.3)
            self.assertEqual(row["dominant_style"], "neutral")

    def test_mapping_reads_intersection_grid_csv_and_missing_file_is_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            mapping_file = self._write_mapping_csv(Path(tmp))

            mapping = IntersectionGridMapping(str(mapping_file)).load()
            missing = IntersectionGridMapping(str(Path(tmp) / "missing.csv")).load()

            self.assertEqual(mapping.get_grid("J1"), (1, 2))
            self.assertIsNone(missing.get_grid("J1"))
            self.assertIn("missing", missing.warning.lower())

    def test_provider_returns_behavior_by_intersection_and_sim_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            behavior_file = self._write_behavior_csv(tmp_dir)
            mapping_file = self._write_mapping_csv(tmp_dir)

            provider = BehaviorProvider(
                style_distribution_file=str(behavior_file),
                intersection_mapping_file=str(mapping_file),
                simulation_start_time="2024-01-01 00:00:00",
                time_bin_minutes=15,
            )

            first_bin = provider.get_behavior("J1", 600)
            second_bin = provider.get_behavior("J1", "2024-01-01 00:16:00")

            self.assertAlmostEqual(first_bin["calm_share"], 0.3)
            self.assertAlmostEqual(first_bin["neutral_share"], 0.35)
            self.assertAlmostEqual(first_bin["aggressive_share"], 0.35)
            self.assertEqual(first_bin["dominant_style"], "neutral")
            self.assertEqual(first_bin["total_trip_count"], 20)
            self.assertAlmostEqual(second_bin["calm_share"], 0.6)
            self.assertEqual(second_bin["dominant_style"], "calm")

    def test_provider_returns_default_for_missing_intersection_or_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            behavior_file = self._write_behavior_csv(tmp_dir)
            mapping_file = self._write_mapping_csv(tmp_dir)
            provider = BehaviorProvider(
                style_distribution_file=str(behavior_file),
                intersection_mapping_file=str(mapping_file),
                simulation_start_time="2024-01-01 00:00:00",
                time_bin_minutes=15,
            )

            self.assertEqual(provider.get_behavior("missing", 0), DEFAULT_BEHAVIOR)
            self.assertEqual(provider.get_behavior("J1", 3600), DEFAULT_BEHAVIOR)

    def test_behavior_config_disabled_by_default_does_not_affect_loading(self):
        for task, agent in (
            ("tsc", "fixedtime"),
            ("tsc_preemption", "fixedtime"),
            ("tsc_preemption_routeEMV", "fixedtime"),
        ):
            args = Namespace(
                task=task,
                agent=agent,
                world="sumo",
                network="sumo4x4",
                prefix="",
                seed=None,
                debug=True,
                interface="libsumo",
                delay_type="apx",
                thread_num=4,
                ngpu="0",
                dataset="onfly",
            )

            config, _ = build_config(args)
            behavior_data = config["world"]["behavior_data"]

            self.assertFalse(behavior_data["enabled"])
            self.assertEqual(behavior_data["style_distribution_file"], "")
            self.assertEqual(behavior_data["intersection_mapping_file"], "")
            self.assertEqual(behavior_data["time_bin_minutes"], 15)
            self.assertEqual(behavior_data["default_behavior"], "uniform")


if __name__ == "__main__":
    unittest.main()
