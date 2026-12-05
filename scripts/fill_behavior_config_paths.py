"""Fill behavior data paths in formal behavior experiment configs.

Only experiment groups 4, 5, and 6 are updated. Baseline groups 1, 2, and 3
remain untouched. Each target config is backed up to a `.bak` file first.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import yaml


ROOT = Path(__file__).resolve().parents[1]
TARGET_CONFIGS = [
    ROOT / "configs" / "experiments_behavior_signal" / "4_dqn_behavior_state.yml",
    ROOT / "configs" / "experiments_behavior_signal" / "5_dqn_behavior_state_reward.yml",
    ROOT / "configs" / "experiments_behavior_signal" / "6_bha_ddqn_full.yml",
    ROOT / "configs" / "tsc" / "exp_4_dqn_behavior_state.yml",
    ROOT / "configs" / "tsc" / "exp_5_dqn_behavior_state_reward.yml",
    ROOT / "configs" / "tsc" / "exp_6_bha_ddqn_full.yml",
]

CHANGSHA_TARGET_CONFIGS = [
    ROOT / "configs" / "experiments_behavior_signal_changsha" / "4_dqn_behavior_state_changsha.yml",
    ROOT / "configs" / "experiments_behavior_signal_changsha" / "5_dqn_behavior_state_reward_changsha.yml",
    ROOT / "configs" / "experiments_behavior_signal_changsha" / "6_bha_ddqn_full_changsha.yml",
    ROOT / "configs" / "tsc" / "exp_changsha_4_dqn_behavior_state.yml",
    ROOT / "configs" / "tsc" / "exp_changsha_5_dqn_behavior_state_reward.yml",
    ROOT / "configs" / "tsc" / "exp_changsha_6_bha_ddqn_full.yml",
]


def load_yaml(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def dump_yaml(path: Path, data: Dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)


def backup(path: Path) -> None:
    shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))


def update_config(path: Path, style_file: str, mapping_file: str, simulation_start_time: str) -> None:
    data = load_yaml(path)
    world = data.setdefault("world", {})
    if not isinstance(world, dict):
        raise ValueError(f"world section is not a mapping in {path}")
    behavior_data = world.setdefault("behavior_data", {})
    if not isinstance(behavior_data, dict):
        raise ValueError(f"world.behavior_data section is not a mapping in {path}")
    behavior_data["enabled"] = True
    behavior_data["style_distribution_file"] = style_file
    behavior_data["intersection_mapping_file"] = mapping_file
    behavior_data["simulation_start_time"] = simulation_start_time
    behavior_data.setdefault("time_bin_minutes", 15)
    behavior_data.setdefault("default_behavior", "uniform")
    backup(path)
    dump_yaml(path, data)


def validate_ready_inputs(style_path: Path, mapping_path: Path, simulation_start_time: str) -> bool:
    if not style_path.exists():
        print(f"[FAIL] style_file does not exist: {style_path}")
        return False
    if not mapping_path.exists():
        print(f"[FAIL] mapping_file does not exist: {mapping_path}")
        return False
    if not simulation_start_time.strip():
        print("[FAIL] simulation_start_time is empty")
        return False

    try:
        import pandas as pd

        mapping = pd.read_csv(mapping_path)
    except Exception as exc:
        print(f"[FAIL] could not read mapping_file: {exc}")
        return False

    required = {"intersection_id", "grid_x", "grid_y", "note"}
    missing = sorted(required - set(mapping.columns))
    if missing:
        print(f"[FAIL] mapping_file missing required columns: {missing}")
        return False
    if mapping[["intersection_id", "grid_x", "grid_y"]].isnull().any().any():
        print("[FAIL] mapping_file contains empty intersection_id/grid_x/grid_y")
        return False
    notes = " ".join(str(value) for value in mapping["note"].fillna("").tolist())
    if "NOT_READY" in notes or "TECHNICAL_VALIDATION_ONLY" in notes:
        print("[FAIL] mapping_file still contains NOT_READY or TECHNICAL_VALIDATION_ONLY note")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default="", help="Optional city-specific config set, e.g. changsha")
    parser.add_argument("--style_file", required=True)
    parser.add_argument("--mapping_file", required=True)
    parser.add_argument("--simulation_start_time", required=True)
    args = parser.parse_args()

    style_path = Path(args.style_file)
    mapping_path = Path(args.mapping_file)
    if not validate_ready_inputs(style_path, mapping_path, args.simulation_start_time):
        return 1

    target_configs = CHANGSHA_TARGET_CONFIGS if args.city == "changsha" else TARGET_CONFIGS

    for path in target_configs:
        if not path.exists():
            print(f"[FAIL] target config is missing: {path}")
            return 1

    for path in target_configs:
        update_config(
            path=path,
            style_file=str(style_path),
            mapping_file=str(mapping_path),
            simulation_start_time=args.simulation_start_time,
        )
        print(f"[PASS] updated {path}")

    checker = ROOT / "scripts" / "check_behavior_data_ready.py"
    checker_cmd = [sys.executable, str(checker)]
    if args.city == "changsha":
        checker_cmd.extend(["--city", "changsha", "--network", "changsha4x4"])
    result = subprocess.run(checker_cmd, cwd=str(ROOT), check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
