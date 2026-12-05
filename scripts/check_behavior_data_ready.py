"""Check whether behavior data is ready for formal signal-control experiments.

This script is a formal-experiment gate. It only validates configuration and
CSV inputs; it does not run training or change algorithm, action, observation,
or reward logic.
"""

from __future__ import annotations

import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
FORMAL_CONFIG_DIR = ROOT / "configs" / "experiments_behavior_signal"
CHANGSHA_CONFIG_DIR = ROOT / "configs" / "experiments_behavior_signal_changsha"
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary"
REPORT_PATH = SUMMARY_DIR / "behavior_data_check_report.txt"
MANIFEST_PATH = SUMMARY_DIR / "experiment_manifest.csv"

FORMAL_EXPERIMENTS = [
    ("1", "1_fixedtime_signal_only", "fixedtime", "configs/experiments_behavior_signal/1_fixedtime_signal_only.yml", "formal_1_fixedtime_seed{seed}"),
    ("2", "2_maxpressure_signal_only", "maxpressure", "configs/experiments_behavior_signal/2_maxpressure_signal_only.yml", "formal_2_maxpressure_seed{seed}"),
    ("3", "3_dqn_signal_only", "dqn", "configs/experiments_behavior_signal/3_dqn_signal_only.yml", "formal_3_dqn_seed{seed}"),
    ("4", "4_dqn_behavior_state", "dqn", "configs/experiments_behavior_signal/4_dqn_behavior_state.yml", "formal_4_dqn_behavior_state_seed{seed}"),
    ("5", "5_dqn_behavior_state_reward", "dqn", "configs/experiments_behavior_signal/5_dqn_behavior_state_reward.yml", "formal_5_dqn_behavior_state_reward_seed{seed}"),
    ("6", "6_bha_ddqn_full", "bha_ddqn", "configs/experiments_behavior_signal/6_bha_ddqn_full.yml", "formal_6_bha_ddqn_seed{seed}"),
]

CHANGSHA_EXPERIMENTS = [
    ("1", "1_fixedtime_signal_only_changsha", "fixedtime", "configs/experiments_behavior_signal_changsha/1_fixedtime_signal_only_changsha.yml", "formal_changsha_1_fixedtime_seed{seed}"),
    ("2", "2_maxpressure_signal_only_changsha", "maxpressure", "configs/experiments_behavior_signal_changsha/2_maxpressure_signal_only_changsha.yml", "formal_changsha_2_maxpressure_seed{seed}"),
    ("3", "3_dqn_signal_only_changsha", "dqn", "configs/experiments_behavior_signal_changsha/3_dqn_signal_only_changsha.yml", "formal_changsha_3_dqn_seed{seed}"),
    ("4", "4_dqn_behavior_state_changsha", "dqn", "configs/experiments_behavior_signal_changsha/4_dqn_behavior_state_changsha.yml", "formal_changsha_4_dqn_behavior_state_seed{seed}"),
    ("5", "5_dqn_behavior_state_reward_changsha", "dqn", "configs/experiments_behavior_signal_changsha/5_dqn_behavior_state_reward_changsha.yml", "formal_changsha_5_dqn_behavior_state_reward_seed{seed}"),
    ("6", "6_bha_ddqn_full_changsha", "bha_ddqn", "configs/experiments_behavior_signal_changsha/6_bha_ddqn_full_changsha.yml", "formal_changsha_6_bha_ddqn_seed{seed}"),
]


@dataclass
class CheckMessage:
    level: str
    item: str
    message: str

    def line(self) -> str:
        return f"[{self.level}] {self.item}: {self.message}"


def load_yaml(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data


def as_path(value: object) -> Optional[Path]:
    if value is None or str(value).strip() == "":
        return None
    candidate = Path(str(value))
    return candidate if candidate.is_absolute() else ROOT / candidate


def normalize_columns(columns: Iterable[str]) -> Dict[str, str]:
    return {str(column).strip().lower(): str(column) for column in columns}


def has_columns(columns: Dict[str, str], required: Sequence[str]) -> bool:
    return all(column.lower() in columns for column in required)


def check_style_file(path: Optional[Path], messages: List[CheckMessage]) -> None:
    item = "style_distribution_file"
    if path is None:
        messages.append(CheckMessage("FAIL", item, "path is empty; formal behavior experiments are NOT READY"))
        return
    if not path.exists():
        messages.append(CheckMessage("FAIL", item, f"file does not exist: {path}"))
        return

    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        messages.append(CheckMessage("FAIL", item, f"could not read CSV: {exc}"))
        return

    columns = normalize_columns(frame.columns)
    required_base = ["grid_x", "grid_y", "time_bin"]
    if has_columns(columns, required_base):
        messages.append(CheckMessage("PASS", item, "contains grid_x, grid_y, time_bin"))
    else:
        missing = [column for column in required_base if column not in columns]
        messages.append(CheckMessage("FAIL", item, f"missing required columns: {', '.join(missing)}"))

    share_cols = ["calm_share", "neutral_share", "aggressive_share"]
    count_cols = ["calm_count", "neutral_count", "aggressive_count"]
    if has_columns(columns, share_cols):
        messages.append(CheckMessage("PASS", item, "contains calm/neutral/aggressive share columns"))
    elif has_columns(columns, count_cols):
        messages.append(CheckMessage("WARN", item, "share columns missing, but count columns exist and can be auto-computed"))
    else:
        messages.append(
            CheckMessage(
                "FAIL",
                item,
                "missing share columns and count fallback columns for calm/neutral/aggressive",
            )
        )

    required_existing = [columns[column] for column in required_base if column in columns]
    if required_existing and frame[required_existing].isnull().any().any():
        messages.append(CheckMessage("FAIL", item, "required key columns contain empty values"))
    elif required_existing:
        messages.append(CheckMessage("PASS", item, "required key columns contain no empty values"))


def check_mapping_file(path: Optional[Path], messages: List[CheckMessage]) -> None:
    item = "intersection_mapping_file"
    if path is None:
        messages.append(CheckMessage("FAIL", item, "path is empty; formal behavior experiments are NOT READY"))
        return
    if not path.exists():
        messages.append(CheckMessage("FAIL", item, f"file does not exist: {path}"))
        return

    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        messages.append(CheckMessage("FAIL", item, f"could not read CSV: {exc}"))
        return

    columns = normalize_columns(frame.columns)
    required = ["intersection_id", "grid_x", "grid_y"]
    if has_columns(columns, required):
        messages.append(CheckMessage("PASS", item, "contains intersection_id, grid_x, grid_y"))
    else:
        missing = [column for column in required if column not in columns]
        messages.append(CheckMessage("FAIL", item, f"missing required columns: {', '.join(missing)}"))
        return

    actual_required = [columns[column] for column in required]
    if frame[actual_required].isnull().any().any():
        messages.append(CheckMessage("FAIL", item, "required columns contain empty values"))
    else:
        messages.append(CheckMessage("PASS", item, "required columns contain no empty values"))

    intersection_column = columns["intersection_id"]
    duplicate_count = int(frame[intersection_column].duplicated().sum())
    if duplicate_count:
        messages.append(CheckMessage("FAIL", item, f"contains {duplicate_count} duplicate intersection_id values"))
    else:
        messages.append(CheckMessage("PASS", item, "contains no duplicate intersection_id values"))


def changsha_signal_ids(network: str) -> List[str]:
    if network != "changsha4x4":
        return []
    net_xml = ROOT / "data" / "raw_data" / "changsha4x4" / "changsha4x4.net.xml"
    if not net_xml.exists():
        return []
    tree = ET.parse(net_xml)
    root = tree.getroot()
    return sorted(
        junction.attrib.get("id", "")
        for junction in root.findall("junction")
        if junction.attrib.get("type") == "traffic_light" and junction.attrib.get("id")
    )


def check_formal_style_file(path: Path, messages: List[CheckMessage]) -> None:
    item = "changsha_formal_behavior_mix"
    if not path.exists():
        messages.append(CheckMessage("FAIL", item, f"formal behavior mix is missing: {path}"))
        return
    header = pd.read_csv(path, nrows=0)
    columns = normalize_columns(header.columns)
    required = [
        "grid_x",
        "grid_y",
        "time_bin",
        "valid_style_count",
        "calm_share",
        "neutral_share",
        "aggressive_share",
        "noise_share",
    ]
    missing = [column for column in required if column not in columns]
    if missing:
        messages.append(CheckMessage("FAIL", item, f"missing required columns: {', '.join(missing)}"))
        return
    close_rows = 0
    total_rows = 0
    for chunk in pd.read_csv(
        path,
        usecols=[columns["calm_share"], columns["neutral_share"], columns["aggressive_share"]],
        chunksize=500_000,
    ):
        share_sum = chunk.sum(axis=1)
        close_rows += int(((share_sum - 1.0).abs() <= 0.01).sum())
        total_rows += int(len(chunk))
    ratio = close_rows / total_rows if total_rows else 0.0
    if ratio >= 0.999:
        messages.append(CheckMessage("PASS", item, f"formal shares sum to one; close_ratio={ratio:.6f}"))
    else:
        messages.append(CheckMessage("FAIL", item, f"formal shares do not sum to one enough; close_ratio={ratio:.6f}"))


def check_changsha_mapping(path: Path, expected_ids: List[str], messages: List[CheckMessage]) -> None:
    item = "changsha_intersection_mapping"
    if not path.exists():
        messages.append(CheckMessage("FAIL", item, f"mapping file is missing: {path}"))
        return
    frame = pd.read_csv(path)
    columns = normalize_columns(frame.columns)
    required = ["intersection_id", "grid_x", "grid_y"]
    missing = [column for column in required if column not in columns]
    if missing:
        messages.append(CheckMessage("FAIL", item, f"missing required columns: {', '.join(missing)}"))
        return
    if frame[[columns["intersection_id"], columns["grid_x"], columns["grid_y"]]].isnull().any().any():
        messages.append(CheckMessage("FAIL", item, "mapping contains empty intersection_id/grid_x/grid_y values"))
    else:
        messages.append(CheckMessage("PASS", item, "mapping contains no empty intersection_id/grid_x/grid_y values"))
    ids = sorted(str(value) for value in frame[columns["intersection_id"]].dropna().tolist())
    if sorted(expected_ids) == ids:
        messages.append(CheckMessage("PASS", item, "mapping covers all 16 Changsha signal intersections"))
    else:
        missing_ids = sorted(set(expected_ids) - set(ids))
        extra_ids = sorted(set(ids) - set(expected_ids))
        messages.append(CheckMessage("FAIL", item, f"mapping ids mismatch; missing={missing_ids}; extra={extra_ids}"))
    note_col = columns.get("note")
    if note_col:
        notes = " ".join(str(value) for value in frame[note_col].fillna("").tolist())
        if "NOT_READY" in notes:
            messages.append(CheckMessage("FAIL", item, "mapping contains NOT_READY note"))
        else:
            messages.append(CheckMessage("PASS", item, "mapping does not contain NOT_READY note"))
        if "TECHNICAL_VALIDATION_ONLY" in notes:
            messages.append(CheckMessage("FAIL", item, "mapping contains TECHNICAL_VALIDATION_ONLY note"))
        else:
            messages.append(CheckMessage("PASS", item, "mapping does not contain TECHNICAL_VALIDATION_ONLY note"))


def check_changsha_configs(network: str) -> List[CheckMessage]:
    messages: List[CheckMessage] = []
    expected_ids = changsha_signal_ids(network)
    if len(expected_ids) == 16:
        messages.append(CheckMessage("PASS", "changsha4x4_network", "traffic_light_count=16"))
    else:
        messages.append(CheckMessage("FAIL", "changsha4x4_network", f"traffic_light_count={len(expected_ids)}; expected 16"))

    behavior_style_path = ROOT / "data" / "behavior" / "changsha" / "grid_time_style_distribution_wide_formal.csv"
    behavior_mapping_path = ROOT / "data" / "behavior" / "changsha" / "intersection_grid_mapping.csv"

    for _, experiment_name, _, config_file, _ in CHANGSHA_EXPERIMENTS:
        path = ROOT / config_file
        if not path.exists():
            messages.append(CheckMessage("FAIL", experiment_name, f"config file is missing: {path}"))
            continue
        config = load_yaml(path)
        world = config.get("world", {}) if isinstance(config.get("world", {}), dict) else {}
        for key in ["only_signal_control", "disable_route_guidance", "disable_emv_injection", "disable_emv_preemption"]:
            if world.get(key) is True:
                messages.append(CheckMessage("PASS", experiment_name, f"{key}=true"))
            else:
                messages.append(CheckMessage("FAIL", experiment_name, f"{key} must be true"))
        if world.get("network") != network:
            messages.append(CheckMessage("FAIL", experiment_name, f"network must be {network}"))
        behavior_data = world.get("behavior_data", {}) if isinstance(world.get("behavior_data", {}), dict) else {}
        if behavior_data.get("enabled") is True:
            style_path = as_path(behavior_data.get("style_distribution_file"))
            mapping_path = as_path(behavior_data.get("intersection_mapping_file"))
            if style_path is None:
                messages.append(CheckMessage("FAIL", experiment_name, "style_distribution_file is empty"))
            elif style_path.exists():
                messages.append(CheckMessage("PASS", experiment_name, f"style_distribution_file={style_path}"))
            else:
                messages.append(CheckMessage("FAIL", experiment_name, f"style_distribution_file does not exist: {style_path}"))
            if mapping_path is None:
                messages.append(CheckMessage("FAIL", experiment_name, "intersection_mapping_file is empty"))
            elif mapping_path.exists():
                messages.append(CheckMessage("PASS", experiment_name, f"intersection_mapping_file={mapping_path}"))
            else:
                messages.append(CheckMessage("FAIL", experiment_name, f"intersection_mapping_file does not exist: {mapping_path}"))
            start_time = str(behavior_data.get("simulation_start_time", "")).strip()
            if not start_time:
                messages.append(CheckMessage("FAIL", experiment_name, "simulation_start_time is empty"))
            else:
                messages.append(CheckMessage("PASS", experiment_name, f"simulation_start_time={start_time}"))

    check_formal_style_file(behavior_style_path, messages)
    check_changsha_mapping(behavior_mapping_path, expected_ids, messages)
    return messages


def check_formal_configs(config_dir: Path = FORMAL_CONFIG_DIR) -> List[CheckMessage]:
    messages: List[CheckMessage] = []
    behavior_style_path: Optional[Path] = None
    behavior_mapping_path: Optional[Path] = None

    for _, experiment_name, _, config_file, _ in FORMAL_EXPERIMENTS:
        path = ROOT / config_file
        if not path.exists():
            messages.append(CheckMessage("FAIL", experiment_name, f"config file is missing: {path}"))
            continue

        config = load_yaml(path)
        world = config.get("world", {}) if isinstance(config.get("world", {}), dict) else {}
        if world.get("only_signal_control") is True:
            messages.append(CheckMessage("PASS", experiment_name, "only_signal_control=true"))
        else:
            messages.append(CheckMessage("FAIL", experiment_name, "only_signal_control must be true"))
        if world.get("disable_route_guidance") is True:
            messages.append(CheckMessage("PASS", experiment_name, "disable_route_guidance=true"))
        else:
            messages.append(CheckMessage("FAIL", experiment_name, "disable_route_guidance must be true"))
        if world.get("disable_emv_injection") is True:
            messages.append(CheckMessage("PASS", experiment_name, "disable_emv_injection=true"))
        else:
            messages.append(CheckMessage("FAIL", experiment_name, "disable_emv_injection must be true"))
        if world.get("disable_emv_preemption") is True:
            messages.append(CheckMessage("PASS", experiment_name, "disable_emv_preemption=true"))
        else:
            messages.append(CheckMessage("FAIL", experiment_name, "disable_emv_preemption must be true"))

        behavior_data = world.get("behavior_data", {}) if isinstance(world.get("behavior_data", {}), dict) else {}
        if behavior_data.get("enabled") is True:
            style_path = as_path(behavior_data.get("style_distribution_file"))
            mapping_path = as_path(behavior_data.get("intersection_mapping_file"))
            start_time = str(behavior_data.get("simulation_start_time", "")).strip()
            if behavior_style_path is None:
                behavior_style_path = style_path
            if behavior_mapping_path is None:
                behavior_mapping_path = mapping_path
            if not start_time:
                messages.append(CheckMessage("FAIL", experiment_name, "simulation_start_time is empty"))
            else:
                messages.append(CheckMessage("PASS", experiment_name, f"simulation_start_time={start_time}"))

    check_style_file(behavior_style_path, messages)
    check_mapping_file(behavior_mapping_path, messages)
    return messages


def write_report(messages: Sequence[CheckMessage]) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    fail_count = sum(message.level == "FAIL" for message in messages)
    warn_count = sum(message.level == "WARN" for message in messages)
    status = "PASS" if fail_count == 0 else "FAIL"
    lines = [
        "Behavior data readiness check for formal experiments",
        f"Status: {status}",
        f"FAIL={fail_count} WARN={warn_count}",
        "",
        *[message.line() for message in messages],
        "",
        "Formal training is allowed only when Status is PASS.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(seeds: Sequence[int] = (42, 43, 44), city: str = "", network: str = "sumo1x1") -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "experiment_id",
        "experiment_name",
        "agent",
        "config_file",
        "behavior_data_enabled",
        "behavior_state_enabled",
        "behavior_reward_enabled",
        "only_signal_control",
        "disable_route_guidance",
        "interface",
        "network",
        "seed",
        "episodes",
        "steps",
        "test_steps",
        "prefix",
        "status",
    ]
    city_key = city.strip().lower()
    experiments = CHANGSHA_EXPERIMENTS if city_key == "changsha" else FORMAL_EXPERIMENTS
    network_name = network if city_key else "sumo1x1"
    status_by_prefix: Dict[str, str] = {}
    if city_key == "changsha":
        status_path = SUMMARY_DIR / "formal_changsha_run_status.csv"
        if status_path.exists():
            with status_path.open("r", encoding="utf-8-sig", newline="") as status_handle:
                for row in csv.DictReader(status_handle):
                    prefix = str(row.get("prefix", "")).strip()
                    if prefix:
                        status_by_prefix[prefix] = str(row.get("status", "PLANNED")).strip() or "PLANNED"

    with MANIFEST_PATH.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for experiment_id, experiment_name, agent, config_file, prefix_template in experiments:
            config = load_yaml(ROOT / config_file)
            world = config.get("world", {}) if isinstance(config.get("world", {}), dict) else {}
            trainer = config.get("trainer", {}) if isinstance(config.get("trainer", {}), dict) else {}
            behavior_data = world.get("behavior_data", {}) if isinstance(world.get("behavior_data", {}), dict) else {}
            behavior_state = world.get("behavior_state", {}) if isinstance(world.get("behavior_state", {}), dict) else {}
            behavior_reward = world.get("behavior_reward", {}) if isinstance(world.get("behavior_reward", {}), dict) else {}
            for seed in seeds:
                prefix = prefix_template.format(seed=seed)
                writer.writerow(
                    {
                        "experiment_id": experiment_id,
                        "experiment_name": experiment_name,
                        "agent": agent,
                        "config_file": config_file,
                        "behavior_data_enabled": bool(behavior_data.get("enabled", False)),
                        "behavior_state_enabled": bool(behavior_state.get("enabled", False)),
                        "behavior_reward_enabled": bool(behavior_reward.get("enabled", False)),
                        "only_signal_control": bool(world.get("only_signal_control", False)),
                        "disable_route_guidance": bool(world.get("disable_route_guidance", False)),
                        "interface": "traci",
                        "network": network_name,
                        "seed": seed,
                        "episodes": trainer.get("episodes", 100),
                        "steps": trainer.get("steps", 3600),
                        "test_steps": trainer.get("test_steps", 3600),
                        "prefix": prefix,
                        "status": status_by_prefix.get(prefix, "PLANNED"),
                    }
                )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-only", action="store_true", help="Only write the planned experiment manifest")
    parser.add_argument("--city", default="", help="Optional city-specific readiness check, e.g. changsha")
    parser.add_argument("--network", default="sumo1x1", help="Network name for city-specific checks")
    args = parser.parse_args()

    write_manifest(city=args.city, network=args.network)
    if args.manifest_only:
        print(f"[PASS] Wrote {MANIFEST_PATH}")
        return 0

    if args.city == "changsha":
        messages = check_changsha_configs(args.network)
    else:
        messages = check_formal_configs()
    write_report(messages)
    for message in messages:
        print(message.line())
    print(f"[INFO] Report: {REPORT_PATH}")
    print(f"[INFO] Manifest: {MANIFEST_PATH}")
    return 1 if any(message.level == "FAIL" for message in messages) else 0


if __name__ == "__main__":
    sys.exit(main())
