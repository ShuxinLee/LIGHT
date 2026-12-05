from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = ROOT / "outputs/behavior_signal_summary/7g_behavior_heterogeneity_200ep"
CONFIG_ROOT = ROOT / "configs/experiments_behavior_signal_changsha_7g_behavior_heterogeneity_200ep"
SMOKE_CONFIG_ROOT = ROOT / "configs/experiments_behavior_signal_changsha_7g_behavior_heterogeneity_200ep_smoke"
OUTPUT_ROOT = ROOT / "outputs/behavior_signal_7g_behavior_heterogeneity_200ep/changsha"
SMOKE_OUTPUT_ROOT = ROOT / "outputs/behavior_signal_7g_behavior_heterogeneity_smoke/changsha"
STATUS_PATH = SUMMARY_ROOT / "7g_behavior_heterogeneity_200ep_run_status.csv"
SMOKE_STATUS_PATH = SUMMARY_ROOT / "7g_d_smoke_run_status.csv"
MATRIX_PATH = SUMMARY_ROOT / "7g_behavior_heterogeneity_200ep_matrix.csv"
SMOKE_MATRIX_PATH = SUMMARY_ROOT / "7g_behavior_heterogeneity_smoke_matrix.csv"

PROFILE_JSON = ROOT / "data/behavior/changsha/behavior_vehicle_profiles.json"
SCENARIO_DIR = ROOT / "data/behavior/changsha/heterogeneity_scenarios"
ROUTE_DIR = ROOT / "data/sumo/changsha4x4/heterogeneity_scenarios"
SRC_ROUTE = ROOT / "data/raw_data/changsha4x4/changsha4x4.rou.xml"
SRC_NET = ROOT / "data/raw_data/changsha4x4/changsha4x4.net.xml"
MAPPING_FILE = ROOT / "data/behavior/changsha/intersection_grid_mapping.csv"
FORMAL_MAIN_BEHAVIOR = ROOT / "data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_main_subset.csv"
SIM_START = "2023-09-08 18:30:00"
TIME_BINS = pd.date_range(SIM_START, periods=5, freq="15min")

BG_STATUS = ROOT / "outputs/behavior_signal_summary/bg_ppo_200ep/bg_ppo_200ep_run_status.csv"
BG_BY_SEED = ROOT / "outputs/behavior_signal_summary/bg_ppo_200ep/summary_by_seed.csv"
BG_MEAN_STD = ROOT / "outputs/behavior_signal_summary/bg_ppo_200ep/summary_mean_std.csv"

METHODS = [
    {
        "method": "PPO",
        "slug": "ppo",
        "engineering": "PPO",
        "include": "configs/experiments_behavior_signal_changsha_bg_ppo_200ep/exp_bg_01_ppo_base_200ep.yml",
        "model": "ppo",
        "behavior_state": False,
        "gate": False,
        "reuse_name": "PPO",
    },
    {
        "method": "DBH-DRL(PPO)",
        "slug": "dbh_drl_ppo",
        "engineering": "PPO+Concat-BS",
        "include": "configs/experiments_behavior_signal_changsha_bg_ppo_200ep/exp_bg_02_ppo_concat_bs_200ep.yml",
        "model": "ppo",
        "behavior_state": True,
        "gate": False,
        "reuse_name": "PPO+Concat-BS",
    },
    {
        "method": "BG-PPO",
        "slug": "bg_ppo",
        "engineering": "PPO+Gate",
        "include": "configs/experiments_behavior_signal_changsha_bg_ppo_200ep/exp_bg_03_ppo_gate_200ep.yml",
        "model": "bcg_ppo",
        "behavior_state": True,
        "gate": True,
        "reuse_name": "PPO+Gate",
    },
]

SCENARIOS = {
    "calm_dominant": {
        "composition": {"calm": 0.70, "neutral": 0.20, "aggressive": 0.10},
        "description": "Synthetic controlled calm-dominant behavior composition.",
    },
    "balanced_high_entropy": {
        "composition": {"calm": 0.34, "neutral": 0.33, "aggressive": 0.33},
        "description": "Synthetic controlled balanced high-entropy behavior composition.",
    },
    "aggressive_dominant": {
        "composition": {"calm": 0.10, "neutral": 0.20, "aggressive": 0.70},
        "description": "Synthetic controlled aggressive-dominant behavior composition.",
    },
    "spatially_heterogeneous": {
        "composition": {"calm": 0.34, "neutral": 0.33, "aggressive": 0.33},
        "description": "Synthetic controlled spatially heterogeneous behavior composition.",
    },
}

STATUS_FIELDS = [
    "run_name",
    "experiment_type",
    "scenario_name",
    "behavior_composition",
    "method",
    "config",
    "config_name",
    "seed",
    "episodes",
    "steps",
    "test_steps",
    "status",
    "pid",
    "start_time",
    "end_time",
    "last_episode",
    "runtime_seconds",
    "exit_code",
    "output_dir",
    "log_path",
    "behavior_state_file",
    "route_file",
    "vtype_file",
    "route_equivalence_audit",
    "network",
    "prefix",
    "error_summary",
    "notes",
]


def ensure(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def write_text(path: Path, text: str) -> None:
    ensure(path.parent)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    ensure(path.parent)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    ensure(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    tmp.replace(path)


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def entropy(calm: float, neutral: float, aggressive: float) -> float:
    return -sum(p * math.log(p + 1e-12) for p in [calm, neutral, aggressive])


def generate_profiles() -> dict[str, Any]:
    profiles = {
        "profile_source": "SYNTHETIC_CONTROLLED_PROFILE",
        "note": (
            "Parameters are conservative SUMO sensitivity profiles for controlled "
            "experiments. They are not claimed as calibrated real vehicle parameters."
        ),
        "profiles": {
            "calm": {
                "id": "behavior_calm",
                "accel": 1.8,
                "decel": 3.5,
                "tau": 1.4,
                "sigma": 0.25,
                "speedFactor": 0.92,
                "minGap": 2.8,
                "length": 5.0,
                "maxSpeed": 25.0,
                "color": "0.35,0.65,1.00",
            },
            "neutral": {
                "id": "behavior_neutral",
                "accel": 2.4,
                "decel": 4.5,
                "tau": 1.0,
                "sigma": 0.50,
                "speedFactor": 1.00,
                "minGap": 2.5,
                "length": 5.0,
                "maxSpeed": 25.0,
                "color": "0.45,0.45,0.45",
            },
            "aggressive": {
                "id": "behavior_aggressive",
                "accel": 3.0,
                "decel": 5.0,
                "tau": 0.8,
                "sigma": 0.75,
                "speedFactor": 1.08,
                "minGap": 2.0,
                "length": 5.0,
                "maxSpeed": 25.0,
                "color": "1.00,0.45,0.25",
            },
        },
    }
    ensure(PROFILE_JSON.parent)
    PROFILE_JSON.write_text(json.dumps(profiles, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Behavior Vehicle Profile Definition",
        "",
        "Profile source: `SYNTHETIC_CONTROLLED_PROFILE`.",
        "",
        "These parameters are used only for controlled sensitivity experiments. They are conservative SUMO driver-behavior profiles and are not presented as calibrated real-world vehicle parameters.",
        "",
        "| style | accel | decel | tau | sigma | speedFactor | minGap | interpretation |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        "| Calm | 1.8 | 3.5 | 1.4 | 0.25 | 0.92 | 2.8 | Lower acceleration and larger headway/gap. |",
        "| Neutral | 2.4 | 4.5 | 1.0 | 0.50 | 1.00 | 2.5 | SUMO-middle profile. |",
        "| Aggressive | 3.0 | 5.0 | 0.8 | 0.75 | 1.08 | 2.0 | Higher acceleration/speed factor and smaller headway/gap. |",
        "",
        "No route path, OD, action space, reward, or traffic assignment rule is changed.",
    ]
    write_text(SUMMARY_ROOT / "behavior_vehicle_profile_definition.md", "\n".join(lines))
    return profiles


def mapped_grid_pairs() -> pd.DataFrame:
    mapping = pd.read_csv(MAPPING_FILE)
    return mapping[["intersection_id", "grid_x", "grid_y"]].drop_duplicates().reset_index(drop=True)


def spatial_composition(index: int) -> dict[str, float]:
    variants = [
        {"calm": 0.70, "neutral": 0.20, "aggressive": 0.10},
        {"calm": 0.10, "neutral": 0.20, "aggressive": 0.70},
        {"calm": 0.34, "neutral": 0.33, "aggressive": 0.33},
    ]
    return variants[index % len(variants)]


def build_behavior_state_files() -> dict[str, Path]:
    ensure(SCENARIO_DIR)
    mapping = mapped_grid_pairs()
    files: dict[str, Path] = {}
    scenario_reports: list[str] = [
        "# Behavior Scenario Definition",
        "",
        "All synthetic scenarios are explicitly marked as controlled sensitivity settings. They are not observational behavior data.",
        "",
    ]
    for scenario, meta in SCENARIOS.items():
        rows: list[dict[str, Any]] = []
        for idx, row in mapping.iterrows():
            comp = spatial_composition(idx) if scenario == "spatially_heterogeneous" else meta["composition"]
            calm, neutral, aggressive = comp["calm"], comp["neutral"], comp["aggressive"]
            ent = entropy(calm, neutral, aggressive)
            total = 100
            calm_count = int(round(calm * total))
            neutral_count = int(round(neutral * total))
            aggressive_count = total - calm_count - neutral_count
            for time_bin in TIME_BINS:
                rows.append(
                    {
                        "intersection_id": row["intersection_id"],
                        "grid_x": int(row["grid_x"]),
                        "grid_y": int(row["grid_y"]),
                        "time_bin": time_bin.strftime("%Y-%m-%d %H:%M:%S"),
                        "total_trip_count": total,
                        "calm_count": calm_count,
                        "neutral_count": neutral_count,
                        "aggressive_count": aggressive_count,
                        "calm_share": calm,
                        "neutral_share": neutral,
                        "aggressive_share": aggressive,
                        "p_calm": calm,
                        "p_neutral": neutral,
                        "p_aggressive": aggressive,
                        "behavior_entropy": ent,
                        "entropy": ent,
                        "trip_count": total,
                        "synthetic_count": total,
                        "is_default": False,
                        "scenario_name": scenario,
                        "scenario_source": "SYNTHETIC_CONTROLLED_SCENARIO",
                    }
                )
        out = SCENARIO_DIR / f"behavior_state_{scenario}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        files[scenario] = out
        scenario_reports.extend(
            [
                f"## {scenario}",
                "",
                f"- Description: {meta['description']}",
                f"- File: `{rel(out)}`",
                f"- Rows: {len(rows)}",
                f"- Grid-time pairs: {mapping[['grid_x', 'grid_y']].drop_duplicates().shape[0]} grids x {len(TIME_BINS)} time bins",
                f"- Composition: {meta['composition'] if scenario != 'spatially_heterogeneous' else 'varies by mapped grid bucket'}",
                f"- Synthetic label: `SYNTHETIC_CONTROLLED_SCENARIO`",
                "",
            ]
        )
    write_text(SUMMARY_ROOT / "behavior_scenario_definition.md", "\n".join(scenario_reports))
    return files


def stable_unit(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def choose_style(key: str, comp: dict[str, float]) -> str:
    r = stable_unit(key)
    if r < comp["calm"]:
        return "calm"
    if r < comp["calm"] + comp["neutral"]:
        return "neutral"
    return "aggressive"


def route_group_style(first_edge: str) -> dict[str, float]:
    bucket = int(hashlib.sha256(first_edge.encode("utf-8")).hexdigest()[:4], 16) % 3
    if bucket == 0:
        return {"calm": 0.70, "neutral": 0.20, "aggressive": 0.10}
    if bucket == 1:
        return {"calm": 0.10, "neutral": 0.20, "aggressive": 0.70}
    return {"calm": 0.34, "neutral": 0.33, "aggressive": 0.33}


def make_vtype_element(style: str, profile: dict[str, Any]) -> ET.Element:
    element = ET.Element("vType")
    attrs = {
        "id": profile["id"],
        "accel": profile["accel"],
        "decel": profile["decel"],
        "tau": profile["tau"],
        "sigma": profile["sigma"],
        "speedFactor": profile["speedFactor"],
        "minGap": profile["minGap"],
        "length": profile["length"],
        "maxSpeed": profile["maxSpeed"],
        "color": profile["color"],
    }
    for key, value in attrs.items():
        element.set(key, str(value))
    return element


def parse_vehicle_signature(root: ET.Element) -> dict[str, tuple[str, str, str]]:
    sig: dict[str, tuple[str, str, str]] = {}
    for veh in root.findall("vehicle"):
        route = veh.find("route")
        edges = route.get("edges", "") if route is not None else veh.get("route", "")
        sig[veh.get("id", "")] = (veh.get("depart", ""), edges, veh.get("from", "") + "->" + veh.get("to", ""))
    return sig


def generate_route_and_vtype_files(profiles: dict[str, Any]) -> dict[str, dict[str, Path]]:
    ensure(ROUTE_DIR)
    tree = ET.parse(SRC_ROUTE)
    src_root = tree.getroot()
    source_sig = parse_vehicle_signature(src_root)
    outputs: dict[str, dict[str, Path]] = {}
    profile_map = profiles["profiles"]
    for scenario, meta in SCENARIOS.items():
        new_root = ET.Element(src_root.tag, src_root.attrib)
        existing_non_vehicle = [child for child in list(src_root) if child.tag != "vehicle" and child.tag != "vType"]
        for style in ["calm", "neutral", "aggressive"]:
            new_root.append(make_vtype_element(style, profile_map[style]))
        for child in existing_non_vehicle:
            new_root.append(child)
        counts = {"calm": 0, "neutral": 0, "aggressive": 0}
        for veh in src_root.findall("vehicle"):
            copied = ET.fromstring(ET.tostring(veh, encoding="unicode"))
            route = copied.find("route")
            edges = route.get("edges", "") if route is not None else copied.get("route", "")
            first_edge = edges.split()[0] if edges else ""
            comp = route_group_style(first_edge) if scenario == "spatially_heterogeneous" else meta["composition"]
            style = choose_style(copied.get("id", "") + scenario, comp)
            copied.set("type", profile_map[style]["id"])
            counts[style] += 1
            new_root.append(copied)
        route_path = ROUTE_DIR / f"{scenario}.rou.xml"
        ET.ElementTree(new_root).write(route_path, encoding="UTF-8", xml_declaration=True)

        vtype_root = ET.Element("routes")
        for style in ["calm", "neutral", "aggressive"]:
            vtype_root.append(make_vtype_element(style, profile_map[style]))
        vtype_path = ROUTE_DIR / f"{scenario}.vtype.xml"
        ET.ElementTree(vtype_root).write(vtype_path, encoding="UTF-8", xml_declaration=True)

        out_tree = ET.parse(route_path)
        out_sig = parse_vehicle_signature(out_tree.getroot())
        same_ids = set(source_sig) == set(out_sig)
        same_values = all(source_sig[k] == out_sig.get(k) for k in source_sig)
        only_type_changed = same_ids and same_values
        audit_path = ROUTE_DIR / f"{scenario}_route_equivalence_audit.md"
        comp_total = sum(counts.values())
        lines = [
            f"# Route Equivalence Audit: {scenario}",
            "",
            f"Decision: `{'PASS' if only_type_changed else 'FAIL'}`",
            "",
            f"- Source route: `{rel(SRC_ROUTE)}`",
            f"- Scenario route: `{rel(route_path)}`",
            f"- vType file: `{rel(vtype_path)}`",
            f"- Vehicle count source/scenario: {len(source_sig)} / {len(out_sig)}",
            f"- Vehicle IDs unchanged: {same_ids}",
            f"- Depart time and route edges unchanged: {same_values}",
            "- OD and route path are kept fixed because each vehicle keeps the same route edges and depart time.",
            "- Only the vehicle `type` attribute and vType definitions are changed.",
            "",
            "## Behavior Type Composition",
            f"- calm: {counts['calm']} ({counts['calm'] / comp_total:.4f})",
            f"- neutral: {counts['neutral']} ({counts['neutral'] / comp_total:.4f})",
            f"- aggressive: {counts['aggressive']} ({counts['aggressive'] / comp_total:.4f})",
        ]
        write_text(audit_path, "\n".join(lines))
        outputs[scenario] = {"route": route_path, "vtype": vtype_path, "audit": audit_path}
    return outputs


def generate_sim_configs(route_files: dict[str, dict[str, Path]]) -> dict[str, str]:
    networks: dict[str, str] = {}
    for scenario, paths in route_files.items():
        network = f"changsha4x4_behavior_{scenario}"
        cfg = {
            "network": network,
            "interval": 1.0,
            "seed": 42,
            "dir": "data/",
            "roadnetFile": "raw_data/changsha4x4/changsha4x4.net.xml",
            "flowFile": rel(paths["route"]).replace("data/", "", 1),
            "rlTrafficLight": True,
            "no_warning": True,
            "name": f"debug_{network}",
            "yellow_length": 3,
            "gui": False,
            "scale": 1.0,
            "demand_scale": 1.0,
            "base_network": "changsha4x4",
            "behavior_scenario": scenario,
            "vtype_file": rel(paths["vtype"]),
        }
        sim_path = ROOT / f"configs/sim/{network}.cfg"
        ensure(sim_path.parent)
        sim_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        networks[scenario] = network
    return networks


def config_data(
    method: dict[str, Any],
    *,
    scenario: str,
    network: str,
    config_name: str,
    behavior_file: Path,
    route_file: Path,
    vtype_file: Path,
    audit_file: Path,
    episodes: int,
    steps: int,
    test_steps: int,
    output_root: Path,
    smoke: bool,
) -> dict[str, Any]:
    return {
        "includes": [method["include"]],
        "world": {
            "network": network,
            "interface": "libsumo",
            "only_signal_control": True,
            "disable_route_guidance": True,
            "disable_emv_injection": True,
            "disable_emv_preemption": True,
            "disable_reroute": True,
            "disable_dynamic_assignment": True,
            "behavior_data": {
                "enabled": True,
                "style_distribution_file": rel(behavior_file),
                "intersection_mapping_file": rel(MAPPING_FILE),
                "simulation_start_time": SIM_START,
                "time_bin_minutes": 15,
                "default_behavior": "uniform",
            },
            "behavior_state": {"enabled": bool(method["behavior_state"])},
            "behavior_reward": {"enabled": False},
            "behavior_perturbation": {"enabled": False, "mode": "none"},
        },
        "model": {
            "name": method["model"],
            "use_behavior_gate": bool(method["gate"]),
            "use_behavior_graph": False,
            "use_behavior_confidence": False,
            "behavior_gate": bool(method["gate"]),
            "behavior_graph": False,
            "behavior_confidence": False,
            "behavior_confidence_gate": False,
            "use_gpu": True,
            "device": "cuda",
            "log_behavior_gate": bool(method["gate"]),
            "diagnostic_log_interval_steps": 60,
            "diagnostic_dir": f"{rel(output_root)}/diagnostics/{config_name}",
        },
        "trainer": {
            "episodes": episodes,
            "steps": steps,
            "test_steps": test_steps,
            "test_when_train": False,
        },
        "partc_7g_d_behavior_heterogeneity": {
            "stage": "7G-D-Driving-Behavior-Heterogeneity-Sensitivity-200ep",
            "scenario_name": scenario,
            "method": method["method"],
            "engineering_name": method["engineering"],
            "behavior_composition": SCENARIOS[scenario]["composition"],
            "behavior_state_file": rel(behavior_file),
            "route_file": rel(route_file),
            "vtype_file": rel(vtype_file),
            "route_equivalence_audit": rel(audit_file),
            "synthetic_behavior_profile": True,
            "demand_scale": 1.0,
            "behavior_reward": False,
            "behavior_graph": False,
            "behavior_confidence": False,
            "smoke": smoke,
        },
    }


def generate_configs_and_matrix(
    behavior_files: dict[str, Path],
    route_files: dict[str, dict[str, Path]],
    networks: dict[str, str],
    *,
    smoke: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    config_root = SMOKE_CONFIG_ROOT if smoke else CONFIG_ROOT
    output_root = SMOKE_OUTPUT_ROOT if smoke else OUTPUT_ROOT
    episodes, steps, test_steps = (1, 300, 300) if smoke else (200, 3600, 3600)
    for scenario in SCENARIOS:
        for method in METHODS:
            config_name = (
                f"exp_7g_behavior_smoke_{scenario}_{method['slug']}"
                if smoke
                else f"exp_7g_behavior_200ep_{scenario}_{method['slug']}"
            )
            config_path = config_root / f"{config_name}.yml"
            write_yaml(
                config_path,
                config_data(
                    method,
                    scenario=scenario,
                    network=networks[scenario],
                    config_name=config_name,
                    behavior_file=behavior_files[scenario],
                    route_file=route_files[scenario]["route"],
                    vtype_file=route_files[scenario]["vtype"],
                    audit_file=route_files[scenario]["audit"],
                    episodes=episodes,
                    steps=steps,
                    test_steps=test_steps,
                    output_root=output_root,
                    smoke=smoke,
                ),
            )
            write_yaml(ROOT / f"configs/tsc/{config_name}.yml", {"includes": [rel(config_path)]})
            seeds = [42] if smoke else [42, 43, 44]
            for seed in seeds:
                prefix = (
                    f"7g_behavior_smoke_{scenario}_{method['slug']}_seed{seed}"
                    if smoke
                    else f"7g_behavior_200ep_{scenario}_{method['slug']}_seed{seed}"
                )
                rows.append(
                    {
                        "run_name": prefix,
                        "experiment_type": "behavior_heterogeneity_smoke" if smoke else "behavior_heterogeneity",
                        "scenario_name": scenario,
                        "behavior_composition": json.dumps(SCENARIOS[scenario]["composition"], sort_keys=True),
                        "method": method["method"],
                        "config": rel(config_path),
                        "config_name": config_name,
                        "seed": seed,
                        "episodes": episodes,
                        "steps": steps,
                        "test_steps": test_steps,
                        "status": "PENDING",
                        "pid": "",
                        "start_time": "",
                        "end_time": "",
                        "last_episode": "",
                        "runtime_seconds": "",
                        "exit_code": "",
                        "output_dir": f"{rel(output_root)}/{prefix}",
                        "log_path": f"{rel(output_root)}/logs/{prefix}.log",
                        "behavior_state_file": rel(behavior_files[scenario]),
                        "route_file": rel(route_files[scenario]["route"]),
                        "vtype_file": rel(route_files[scenario]["vtype"]),
                        "route_equivalence_audit": rel(route_files[scenario]["audit"]),
                        "network": networks[scenario],
                        "prefix": prefix,
                        "error_summary": "",
                        "notes": "SMOKE 7G-D behavior heterogeneity run" if smoke else "new 200ep behavior heterogeneity run; real_observed reused from 7E",
                    }
                )
    write_csv(SMOKE_MATRIX_PATH if smoke else MATRIX_PATH, rows, STATUS_FIELDS)
    return rows


def audit_reuse() -> str:
    required = [BG_STATUS, BG_BY_SEED, BG_MEAN_STD]
    missing = [p for p in required if not p.exists()]
    rows = read_csv(BG_STATUS)
    wanted = {m["reuse_name"] for m in METHODS}
    subset = [row for row in rows if row.get("experiment_name") in wanted]
    seeds_by_method: dict[str, set[str]] = {name: set() for name in wanted}
    bad = []
    for row in subset:
        seeds_by_method.setdefault(row.get("experiment_name", ""), set()).add(str(row.get("seed", "")))
        if row.get("status") != "COMPLETED":
            bad.append(row.get("prefix", row.get("experiment_name", "")))
    complete = (
        not missing
        and len(subset) == 9
        and not bad
        and all(seeds == {"42", "43", "44"} for seeds in seeds_by_method.values())
    )
    decision = "REUSED_EXISTING_200EP" if complete else "DIFFERENT_RUN_VERSION"
    lines = [
        "# real_observed Reuse Audit",
        "",
        f"Reuse decision: `{decision}`",
        "",
        "Checked files:",
    ]
    lines.extend([f"- `{rel(p)}`: {'exists' if p.exists() else 'MISSING'}" for p in required])
    lines.extend(["", "| method | seeds | complete |", "|---|---|---|"])
    for name, seeds in sorted(seeds_by_method.items()):
        lines.append(f"| {name} | {', '.join(sorted(seeds))} | {seeds == {'42', '43', '44'}} |")
    lines.extend(
        [
            "",
            "Boundary:",
            "- real_observed reuses the Stage 7E 200ep PPO, PPO+Concat-BS/DBH-DRL(PPO), and PPO+Gate/BG-PPO runs.",
            "- No new real_observed 200ep training task is scheduled in 7G-D.",
            "- If later config equivalence is disputed, keep this version separated instead of silently mixing it.",
        ]
    )
    write_text(SUMMARY_ROOT / "real_observed_reuse_audit.md", "\n".join(lines))
    return decision


def write_feasibility_audit() -> bool:
    route_text = SRC_ROUTE.read_text(encoding="utf-8", errors="ignore")
    has_vehicle = "<vehicle" in route_text
    has_route_edges = "<route edges=" in route_text
    has_vtype = "<vType" in route_text
    world_support = True
    passed = SRC_ROUTE.exists() and SRC_NET.exists() and has_vehicle and has_route_edges and world_support
    lines = [
        "# 7G-D Behavior Feasibility Audit",
        "",
        f"Decision: `{'PASS' if passed else 'FAIL'}`",
        "",
        f"- Source route exists: {SRC_ROUTE.exists()}",
        f"- Source net exists: {SRC_NET.exists()}",
        f"- Existing route file has vType support: {has_vtype}",
        f"- Existing route file has per-vehicle route edges: {has_route_edges}",
        "- SUMO supports vType parameters such as accel, decel, tau, sigma, speedFactor, and minGap.",
        "- world_sumo.py starts SUMO with `-n roadnetFile -r flowFile` when `combined_file` is absent; a route file containing vType definitions and typed vehicles is therefore loadable without changing world code.",
        "- Vehicle route edges, vehicle IDs, and depart times can be held constant while assigning vehicle `type` values.",
        "- Behavior state files can be generated with the same grid-time schema used by the existing BehaviorProvider.",
        "- No reroute, route guidance, dynamic assignment, reward, action, or phase definition change is needed.",
        "",
        "Critical condition: the stage proceeds only because both vehicle dynamics and behavior-state inputs can be changed consistently. It is not an observation-only perturbation.",
    ]
    write_text(SUMMARY_ROOT / "7g_d_behavior_feasibility_audit.md", "\n".join(lines))
    return passed


def write_pre_run_check(
    rows: list[dict[str, Any]],
    smoke_rows: list[dict[str, Any]],
    reuse_decision: str,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    feasibility_text = (SUMMARY_ROOT / "7g_d_behavior_feasibility_audit.md").read_text(encoding="utf-8")
    if "Decision: `PASS`" not in feasibility_text:
        errors.append("behavior feasibility audit did not pass")
    if not PROFILE_JSON.exists():
        errors.append("behavior vehicle profiles missing")
    if reuse_decision != "REUSED_EXISTING_200EP":
        errors.append(f"real_observed reuse is not confirmed: {reuse_decision}")
    if len(rows) != 36:
        errors.append(f"expected 36 formal rows, found {len(rows)}")
    if len(smoke_rows) != 12:
        errors.append(f"expected 12 smoke rows, found {len(smoke_rows)}")
    for field in ["run_name", "output_dir", "log_path"]:
        values = [row[field] for row in rows]
        if len(values) != len(set(values)):
            errors.append(f"formal {field} is not unique")
    allowed_scenarios = set(SCENARIOS)
    for row in rows + smoke_rows:
        if row["scenario_name"] not in allowed_scenarios:
            errors.append(f"unexpected scenario: {row['scenario_name']}")
        for key in ["config", "behavior_state_file", "route_file", "vtype_file", "route_equivalence_audit"]:
            if not (ROOT / row[key]).exists():
                errors.append(f"{key} missing: {row[key]}")
        audit = ROOT / row["route_equivalence_audit"]
        if audit.exists() and "Decision: `PASS`" not in audit.read_text(encoding="utf-8", errors="ignore"):
            errors.append(f"route equivalence audit failed: {row['route_equivalence_audit']}")
        cfg = yaml.safe_load((ROOT / row["config"]).read_text(encoding="utf-8")) or {}
        world = cfg.get("world", {})
        model = cfg.get("model", {})
        trainer = cfg.get("trainer", {})
        if world.get("only_signal_control") is not True:
            errors.append(f"{row['config']}: only_signal_control not true")
        if world.get("disable_route_guidance") is not True:
            errors.append(f"{row['config']}: disable_route_guidance not true")
        if world.get("disable_reroute") is not True:
            errors.append(f"{row['config']}: disable_reroute not true")
        if world.get("disable_dynamic_assignment") is not True:
            errors.append(f"{row['config']}: disable_dynamic_assignment not true")
        if world.get("behavior_reward", {}).get("enabled") is not False:
            errors.append(f"{row['config']}: behavior_reward not false")
        if model.get("use_behavior_graph") is not False or model.get("behavior_graph") is not False:
            errors.append(f"{row['config']}: graph not false")
        if model.get("use_behavior_confidence") is not False or model.get("behavior_confidence") is not False:
            errors.append(f"{row['config']}: confidence not false")
        if "smoke" not in row["experiment_type"] and int(trainer.get("episodes", 0)) != 200:
            errors.append(f"{row['config']}: formal task is not 200ep")
        if "smoke" in row["experiment_type"] and int(trainer.get("episodes", 0)) != 1:
            errors.append(f"{row['config']}: smoke task is not 1ep")
    passed = not errors
    lines = [
        "# 7G-D 200ep Pre-run Check",
        "",
        f"Pre-run check passed: {passed}",
        f"real_observed reuse decision: `{reuse_decision}`",
        f"Formal new rows: {len(rows)}",
        f"Smoke rows: {len(smoke_rows)}",
        "",
        "Boundary checks:",
        "- vehicle dynamics and behavior-state inputs are both changed for synthetic scenarios",
        "- OD, depart time, and route path are unchanged",
        "- demand_scale=1.0",
        "- only_signal_control=true",
        "- disable_route_guidance=true",
        "- disable_reroute=true",
        "- disable_dynamic_assignment=true",
        "- behavior_reward=false",
        "- graph/confidence disabled",
        "- no real_observed new training task",
        "- no 100ep task",
        "",
        "Errors:",
    ]
    lines.extend([f"- {err}" for err in errors] or ["- none"])
    write_text(SUMMARY_ROOT / "7g_d_200ep_pre_run_check.md", "\n".join(lines))
    write_text(SUMMARY_ROOT / "7g_d_200ep_failure_audit.md", "# 7G-D Failure Audit\n\nNo failure has been observed before launch.\n")
    return passed, errors


def initialize_status(rows: list[dict[str, Any]], status_path: Path) -> None:
    if status_path.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = SUMMARY_ROOT / f"recovery_backup_{stamp}"
        ensure(backup)
        shutil.copy2(status_path, backup / status_path.name)
        existing = read_csv(status_path)
    else:
        existing = []
    existing_by_run = {r.get("run_name") or r.get("prefix"): r for r in existing}
    merged: list[dict[str, Any]] = []
    for row in rows:
        old = existing_by_run.get(row["run_name"])
        if old and old.get("status") == "COMPLETED":
            row.update(old)
        elif old and old.get("status") in {"RUNNING", "RUNNING_VERIFIED"}:
            row.update(old)
            row["status"] = "PENDING_RETRY"
            row["notes"] = (row.get("notes", "") + "; stale-running-reset-on-prepare").strip("; ")
        elif old and old.get("status") in {"FAILED", "PENDING_RETRY"}:
            row.update(old)
            row["status"] = "PENDING_RETRY"
        merged.append(row)
    write_csv(status_path, merged, STATUS_FIELDS)


def write_runner_scripts() -> None:
    smoke = ROOT / "scripts/run_changsha_7g_behavior_heterogeneity_smoke.sh"
    formal = ROOT / "scripts/run_changsha_7g_behavior_heterogeneity_200ep.sh"
    smoke.write_text(
        """#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lee/anaconda3/envs/tc_cu128/bin/python}"

export SUMO_HOME="${SUMO_HOME:-/usr/share/sumo}"
export PATH="$SUMO_HOME/bin:$PATH"
if [[ -d "$SUMO_HOME/tools" ]]; then
  export PYTHONPATH="$SUMO_HOME/tools:${PYTHONPATH:-}"
fi

"$PYTHON_BIN" "$ROOT_DIR/scripts/run_7g_behavior_heterogeneity_jobs.py" \
  --root "$ROOT_DIR" \
  --matrix outputs/behavior_signal_summary/7g_behavior_heterogeneity_200ep/7g_behavior_heterogeneity_smoke_matrix.csv \
  --status_file outputs/behavior_signal_summary/7g_behavior_heterogeneity_200ep/7g_d_smoke_run_status.csv \
  --max_parallel 1 \
  "$@"
""",
        encoding="utf-8",
        newline="\n",
    )
    formal.write_text(
        """#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lee/anaconda3/envs/tc_cu128/bin/python}"

export SUMO_HOME="${SUMO_HOME:-/usr/share/sumo}"
export PATH="$SUMO_HOME/bin:$PATH"
if [[ -d "$SUMO_HOME/tools" ]]; then
  export PYTHONPATH="$SUMO_HOME/tools:${PYTHONPATH:-}"
fi

"$PYTHON_BIN" "$ROOT_DIR/scripts/run_7g_behavior_heterogeneity_jobs.py" \
  --root "$ROOT_DIR" \
  --matrix outputs/behavior_signal_summary/7g_behavior_heterogeneity_200ep/7g_behavior_heterogeneity_200ep_matrix.csv \
  --status_file outputs/behavior_signal_summary/7g_behavior_heterogeneity_200ep/7g_behavior_heterogeneity_200ep_run_status.csv \
  --max_parallel 2 \
  "$@"
""",
        encoding="utf-8",
        newline="\n",
    )
    smoke.chmod(0o755)
    formal.chmod(0o755)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Stage 7G-D behavior heterogeneity sensitivity artifacts.")
    parser.add_argument("--no_init_status", action="store_true")
    args = parser.parse_args()

    ensure(SUMMARY_ROOT)
    ensure(OUTPUT_ROOT / "logs")
    ensure(SMOKE_OUTPUT_ROOT / "logs")

    feasibility_passed = write_feasibility_audit()
    if not feasibility_passed:
        raise SystemExit("Behavior feasibility audit failed.")
    profiles = generate_profiles()
    behavior_files = build_behavior_state_files()
    route_files = generate_route_and_vtype_files(profiles)
    networks = generate_sim_configs(route_files)
    reuse_decision = audit_reuse()
    formal_rows = generate_configs_and_matrix(behavior_files, route_files, networks, smoke=False)
    smoke_rows = generate_configs_and_matrix(behavior_files, route_files, networks, smoke=True)
    passed, _ = write_pre_run_check(formal_rows, smoke_rows, reuse_decision)
    write_runner_scripts()
    if passed and not args.no_init_status:
        initialize_status(formal_rows, STATUS_PATH)
        initialize_status(smoke_rows, SMOKE_STATUS_PATH)
    print(f"feasibility_passed={feasibility_passed}")
    print(f"reuse_decision={reuse_decision}")
    print(f"pre_run_passed={passed}")
    print(f"formal_status_file={STATUS_PATH}")
    print(f"smoke_status_file={SMOKE_STATUS_PATH}")
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
